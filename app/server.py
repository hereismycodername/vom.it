"""HTTP-сервис репетитора: POST /tutor.

Запуск: uvicorn app.server:app --host 0.0.0.0 --port 8000

Вход принимается «как есть»: числа вместо строк (pandas читает «378» как число),
пропущенные поля и null не дают 422 — всё приводится к строкам. Любая ошибка
внутри даёт безопасный ответ на языке записи, а не пустой JSON.
"""

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, field_validator

from app.tutor import Tutor, fallback_answer

app = FastAPI(title="AI Tutor")
tutor = Tutor()

FIELDS = ("subject", "language", "task", "correct_answer", "student_answer")


class TutorRequest(BaseModel):
    id: Any = None
    subject: Any = ""
    language: Any = "ru"
    task: Any = ""
    correct_answer: Any = ""
    student_answer: Any = ""

    @field_validator(*FIELDS, mode="before")
    @classmethod
    def to_text(cls, v: Any) -> str:
        if v is None:
            return ""
        if isinstance(v, float) and v.is_integer():
            v = int(v)  # 378.0 из pandas -> «378»
        return str(v).strip()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/tutor")
def answer(req: TutorRequest):
    row = {k: str(getattr(req, k)) for k in FIELDS}
    row["language"] = "kk" if row["language"].lower().startswith("kk") else "ru"
    try:
        parsed, _ = tutor.answer(row)
    except Exception:  # noqa: BLE001 — сервис отвечает всегда
        parsed = fallback_answer(row)
    return parsed.to_dict()
