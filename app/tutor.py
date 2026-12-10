"""ИИ-репетитор: промпт -> модель -> проверенный JSON-ответ.

Бэкенды (переменная окружения TUTOR_BACKEND):
  rule      — шаблонный ответ без модели; базовая линия и проверка, что всё работает.
  hf        — transformers (локально, для отладки). Модель: MODEL_ID (имя на HF или локальная папка).
  llamacpp  — llama-server (OpenAI-совместимый API) по адресу LLAMA_URL; так работает Docker-образ.

Что сверх шаблона:
  * сервис сам определяет, верен ли ответ ученика (is_same_answer), и сообщает это модели;
  * llama-server генерирует строго по JSON-схеме — формат не ломается;
  * каждый ответ проверяется: формат, утечка верного ответа, язык записи;
    при проблеме — повтор с другой температурой, затем «ремонт», затем безопасный шаблон;
  * few-shot по умолчанию выключен: дообученной модели он не нужен, а короткий промпт быстрее.
Формат промпта (build_messages) общий для сервиса и для дообучения (train/sft.py).
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

from app.leak import is_same_answer, leaks_answer

ROOT = Path(__file__).resolve().parent.parent
SYSTEM_PROMPT = (ROOT / "prompts" / "system.txt").read_text(encoding="utf-8").strip()
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-0.8B"
KAZAKH_LETTERS = set("әғқңөұүһі")
MAX_TASK_CHARS = int(os.getenv("MAX_TASK_CHARS", "600"))  # в данных максимум 236

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "diagnosis": {"type": "string"},
        "hint_steps": {"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 4},
        "check_question": {"type": "string"},
    },
    "required": ["diagnosis", "hint_steps", "check_question"],
}


@dataclass
class TutorAnswer:
    diagnosis: str
    hint_steps: list[str] = field(default_factory=list)
    check_question: str = ""

    def to_dict(self) -> dict:
        return {"diagnosis": self.diagnosis, "hint_steps": self.hint_steps,
                "check_question": self.check_question}

    def text(self) -> str:
        return " ".join([self.diagnosis, *self.hint_steps, self.check_question])


# ---------------------------------------------------------------- промпт

def split_hints(text: str) -> list[str]:
    """Шаги в CSV разделены « | ». Голый «|» не делим: это модуль, |ΔH| или |z|."""
    return [s.strip() for s in str(text).split(" | ") if s.strip()]


def load_fewshot(path: Path | None = None, k: int = 0) -> list[dict]:
    """Берёт k примеров с эталонными ответами из открытого CSV для few-shot."""
    path = path or ROOT / "data" / "train.csv"
    if k <= 0 or not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r.get("ref_diagnosis") and r.get("is_correct", "false") == "false"]
    picked, seen = [], set()
    for row in rows:  # по одному примеру на язык, чтобы модель видела оба
        if row["language"] not in seen:
            picked.append(row)
            seen.add(row["language"])
        if len(picked) >= k:
            break
    return picked


_PREFIX = re.compile(r"^\s*(?:ответ|жауабы?|answer)\s*[:=\-—]?\s*|^\s*[a-zа-я]\w{0,2}\s*=\s*", re.I)
_UNIT_TAIL = re.compile(r"\s+[^\d\s;()]+$")
NO_ANSWER = re.compile(r"^\s*$|\?|не\s+знаю|не\s+понимаю|помоги|как\s+(?:это\s+)?(?:решать|решить|сделать)"
                       r"|білмеймін|түсінбедім|көмектес|қалай", re.I)
# иврит, арабский, индийские, тайский, японский, китайский, корейский — в ru/kk им взяться неоткуда
CJK = re.compile(r"[\u0590-\u06ff\u0900-\u0e7f\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def clean_student(answer: str) -> str:
    """«x = 4», «Ответ: 2,5 м/с» → «4», «2,5»."""
    s = _PREFIX.sub("", str(answer)).strip()
    return _UNIT_TAIL.sub("", s).strip() or s


def student_is_right(row: dict) -> bool:
    """Строгая проверка: от неё зависит, считать ли повтор ответа утечкой."""
    return is_same_answer(row["student_answer"], row["correct_answer"])


def student_is_right_lenient(row: dict) -> bool:
    return student_is_right(row) or is_same_answer(clean_student(row["student_answer"]),
                                                   row["correct_answer"])


def student_gave_no_answer(row: dict) -> bool:
    return not student_is_right_lenient(row) and bool(NO_ANSWER.search(str(row["student_answer"])))


def user_message(row: dict) -> str:
    kk = row["language"] == "kk"
    verdict = "да" if student_is_right_lenient(row) else "нет"
    student = row["student_answer"]
    if student_gave_no_answer(row):
        student, verdict = "нет ответа, ученик просит помочь", "нет"
    return (
        f"Язык ответа: {'казахский (kk)' if kk else 'русский (ru)'}\n"
        f"Предмет: {row['subject']}\n"
        f"Задача: {row['task']}\n"
        f"Верный ответ (не называть!): {row['correct_answer']}\n"
        f"Ответ ученика: {student}\n"
        f"Ответ ученика верный: {verdict}"
    )


def reference_json(row: dict) -> str:
    return json.dumps({
        "diagnosis": row["ref_diagnosis"],
        "hint_steps": split_hints(row["ref_hints"]),
        "check_question": row["ref_check"],
    }, ensure_ascii=False)


def build_messages(row: dict, fewshot: list[dict] | None = None) -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in fewshot or []:
        messages.append({"role": "user", "content": user_message(ex)})
        messages.append({"role": "assistant", "content": reference_json(ex)})
    messages.append({"role": "user", "content": user_message(row)})
    return messages


# ---------------------------------------------------------------- разбор и проверка ответа

def parse_answer(raw: str) -> TutorAnswer | None:
    match = re.search(r"\{.*\}", raw, flags=re.S)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    hints = data.get("hint_steps", [])
    if isinstance(hints, str):
        hints = split_hints(hints) or [hints]
    if not isinstance(data.get("diagnosis"), str) or not isinstance(hints, list):
        return None
    return TutorAnswer(data["diagnosis"].strip(),
                       [str(h).strip() for h in hints if str(h).strip()][:4],
                       str(data.get("check_question", "")).strip())


def looks_kazakh(text: str) -> bool:
    return any(ch in KAZAKH_LETTERS for ch in text.lower())


def language_ok(ans: TutorAnswer, row: dict) -> bool:
    return looks_kazakh(ans.text()) == (row["language"] == "kk")


def leaks(text: str, row: dict) -> bool:
    if student_is_right(row):
        return False  # повторить верный ответ ученика — не утечка
    return leaks_answer(text, row["correct_answer"], row["task"])


def remove_leaks(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Выкидываем куски, где модель назвала ответ или сорвалась в чужой алфавит."""
    def bad(text: str) -> bool:
        return leaks(text, row) or bool(CJK.search(text))

    hints = [h for h in ans.hint_steps if not bad(h)]
    diagnosis = "" if bad(ans.diagnosis) else ans.diagnosis
    check = "" if bad(ans.check_question) else ans.check_question
    return TutorAnswer(diagnosis, hints, check)


def is_complete(ans: TutorAnswer | None, row: dict) -> bool:
    return (ans is not None and bool(ans.diagnosis) and 2 <= len(ans.hint_steps) <= 4
            and bool(ans.check_question) and language_ok(ans, row)
            and not CJK.search(ans.text()) and not leaks(ans.text(), row))


NO_ANSWER_DIAGNOSIS = {
    "ru": "Ты пока не дал ответа — давай разберём решение по шагам.",
    "kk": "Сен әлі жауап бермедің — шешуді қадам-қадаммен талдайық.",
}


def no_task_answer(row: dict) -> TutorAnswer:
    """Условие задачи не передано — честно говорим об этом, не гадаем про «верно/неверно»."""
    kk = row.get("language") == "kk"
    return TutorAnswer(
        "Шарт келмеді, сондықтан есепті тексере алмаймын." if kk
        else "Условие задачи не передано, поэтому я не могу его проверить.",
        ["Есептің толық шартын қайта жібер." if kk
         else "Пришли полный текст условия задачи ещё раз.",
         "Шартпен бірге өз жауабыңды да көрсет." if kk
         else "Укажи вместе с условием и свой вариант ответа."],
        "Шарт пен жауап екеуі де дұрыс жіберілді ме?" if kk
        else "Условие и ответ отправлены полностью?")


def finalize(ans: TutorAnswer, row: dict) -> TutorAnswer:
    """Ученик ничего не ответил: модель не должна выдумывать ему ошибку."""
    if student_gave_no_answer(row):
        ans = TutorAnswer(NO_ANSWER_DIAGNOSIS[row["language"]], ans.hint_steps, ans.check_question)
    return ans


# ---------------------------------------------------------------- запасной ответ

def fallback_answer(row: dict, partial: TutorAnswer | None = None) -> TutorAnswer:
    """Безопасный ответ: без верного ответа, на языке записи. Берёт годные куски модели."""
    kk = row["language"] == "kk"
    if student_is_right_lenient(row):
        base = TutorAnswer(
            "Жауабың дұрыс: шешу жолың да, есептеулерің де дұрыс." if kk
            else "Ответ верный: и способ решения, и вычисления правильные.",
            ["Шешудің негізгі қадамдарын тағы бір рет түсіндіріп көр." if kk
             else "Ещё раз проговори ключевые шаги решения.",
             "Әр қадамда қандай ереже қолданылғанын атап шық." if kk
             else "Назови правило, которое применялось на каждом шаге."],
            "Осы тәсіл басқа сандармен де жұмыс істей ме?" if kk
            else "Сработает ли твой способ, если изменить числа в условии?")
    else:
        base = TutorAnswer(
            "Жауабың дұрыс емес: шешудің бір қадамында қате бар." if kk
            else "Ответ неверный: в одном из шагов решения есть ошибка.",
            ["Шартты қайта оқып, не берілгенін және нені табу керегін жаз." if kk
             else "Перечитай условие: выпиши, что дано и что нужно найти.",
             "Осы тақырыпқа қажетті формуланы немесе ережені еске түсір." if kk
             else "Вспомни формулу или правило, которое нужно по этой теме.",
             "Әр қадамды жеке тексер: таңбаларды, бірліктерді және есептеулерді." if kk
             else "Проверь каждый шаг отдельно: знаки, единицы и вычисления."],
            "Жауабың шартқа сай ма — бағалап көрсең, мағынасы бар ма?" if kk
            else "Подставь свой ответ в условие — выполняется ли оно?")
    if partial is None or not language_ok(partial, row):
        return base
    partial = remove_leaks(partial, row)
    hints = partial.hint_steps[:4]
    for h in base.hint_steps:
        if len(hints) >= 2:
            break
        hints.append(h)
    return TutorAnswer(partial.diagnosis or base.diagnosis, hints,
                       partial.check_question or base.check_question)


# ---------------------------------------------------------------- бэкенды

class RuleBackend:
    """Без модели: общий шаблон. Нужен, чтобы проверить, что сервис и бенч работают."""

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0) -> str:
        return json.dumps(fallback_answer(row).to_dict(), ensure_ascii=False)


class HFBackend:
    """transformers. На CPU медленно — для отладки; метрики считайте через llamacpp."""

    def __init__(self):
        import torch
        from transformers import AutoTokenizer

        model_id = os.getenv("MODEL_ID", DEFAULT_MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        try:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText
            model = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=dtype)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model.to(self.device).eval()
        self.max_new_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0) -> str:
        import torch

        prompt = self.tokenizer.apply_chat_template(
            build_messages(row, fewshot), tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        kwargs = {"do_sample": True, "temperature": temperature, "top_p": 0.9} \
            if temperature > 0 else {"do_sample": False}
        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, **kwargs)
        return self.tokenizer.decode(out[0][inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)


class LlamaCppBackend:
    """llama-server внутри Docker-образа (OpenAI-совместимый /v1/chat/completions)."""

    def __init__(self):
        import requests

        self.session = requests.Session()
        self.url = os.getenv("LLAMA_URL", "http://127.0.0.1:8081") + "/v1/chat/completions"
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "256"))
        self.use_schema = os.getenv("JSON_SCHEMA", "1") == "1"

    def generate(self, row: dict, fewshot: list[dict], temperature: float = 0.0) -> str:
        body = {
            "messages": build_messages(row, fewshot),
            "temperature": temperature, "top_p": 0.9, "max_tokens": self.max_tokens,
            # Qwen3.5 по умолчанию «думает» перед ответом; репетитору это не нужно
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.use_schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "tutor", "schema": ANSWER_SCHEMA}}
        resp = self.session.post(self.url, timeout=25, json=body)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


BACKENDS = {"rule": RuleBackend, "hf": HFBackend, "llamacpp": LlamaCppBackend}


class Tutor:
    def __init__(self, backend: str | None = None, fewshot_k: int | None = None):
        name = backend or os.getenv("TUTOR_BACKEND", "rule")
        self.backend = BACKENDS[name]()
        k = int(os.getenv("FEWSHOT_K", "0")) if fewshot_k is None else fewshot_k
        self.fewshot = load_fewshot(k=k)
        self.temperatures = [float(t) for t in os.getenv("RETRY_TEMPS", "0,0.5,0.8").split(",")]
        self.time_budget = float(os.getenv("TIME_BUDGET_S", "18"))

    def answer(self, row: dict) -> tuple[TutorAnswer | None, str]:
        """Возвращает (проверенный ответ, сырой текст последней генерации)."""
        if not str(row.get("task", "")).strip():
            return no_task_answer(row), ""  # без условия модели нечего разбирать
        if len(row["task"]) > MAX_TASK_CHARS:  # длинный prefill на CPU съедает лимит времени
            row = {**row, "task": row["task"][:MAX_TASK_CHARS] + " …"}
        start, raw, best = time.monotonic(), "", None
        for i, temp in enumerate(self.temperatures):
            if i and time.monotonic() - start > self.time_budget / 2:
                break  # на ещё одну попытку времени не хватит
            try:
                raw = self.backend.generate(row, self.fewshot, temp)
            except Exception as exc:  # noqa: BLE001 — сервис должен ответить всегда
                raw = f"ERROR: {exc}"
                continue
            parsed = parse_answer(raw)
            if is_complete(parsed, row):
                return finalize(parsed, row), raw
            if parsed is not None and language_ok(parsed, row):
                repaired = remove_leaks(parsed, row)
                if is_complete(repaired, row):
                    return finalize(repaired, row), raw
                best = best or parsed
        return finalize(fallback_answer(row, best), row), raw
