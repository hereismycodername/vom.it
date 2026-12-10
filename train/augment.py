"""Аугментация train.csv для устойчивости к переформулировкам → data/synth_aug.csv.

Новых задач не придумываем: берём записи train.csv и меняем только форму.
1. разговорная обёртка вокруг условия («помоги, как решить…»);
2. ученик не дал ответа («не знаю», «как это решать?», пусто) — диагноз не выдумывает ошибку;
3. верный ответ в другой записи («x = 4», «Ответ: 18»);
4. дополнительные казахские записи с верным ответом.

    python -m train.augment
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from app.tutor import NO_ANSWER_DIAGNOSIS

ROOT = Path(__file__).resolve().parent.parent

WRAP = {
    "ru": [("Помоги, пожалуйста: ", ""), ("Слушай, не понимаю задачу: ", ""),
           ("", " Как это решить?"), ("Как сделать такое? ", ""), ("Учитель задал: ", " Помоги разобраться.")],
    "kk": [("Көмектесші: ", ""), ("Мына есепті қалай шығарамын? ", ""),
           ("", " Қалай шығару керек?"), ("Мұғалім берді: ", " Түсіндірші.")],
}
NO_ANSWER = {
    "ru": ["не знаю", "а как это решать?", "", "помогите, не понимаю", "?"],
    "kk": ["білмеймін", "қалай шығарамын?", "", "түсінбедім, көмектесші", "?"],
}
RIGHT_FMT = {"ru": ["Ответ: {}", "x = {}", "{} "], "kk": ["Жауабы: {}", "x = {}", "{} "]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(ROOT / "data" / "train.csv"))
    ap.add_argument("--out", default=str(ROOT / "data" / "synth_aug.csv"))
    ap.add_argument("--wrap", type=int, default=300)
    ap.add_argument("--noans", type=int, default=200)
    ap.add_argument("--right", type=int, default=120)
    ap.add_argument("--kk-right", type=int, default=200, help="казахский с верным ответом — самое слабое место")
    args = ap.parse_args()

    rnd = random.Random(13)
    with open(args.train, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0].keys())
    wrong = [r for r in rows if r["is_correct"] == "false"]
    right = [r for r in rows if r["is_correct"] == "true"]
    out = []

    for r in rnd.sample(rows, args.wrap):
        pre, post = rnd.choice(WRAP[r["language"]])
        out.append({**r, "task": pre + r["task"] + post})

    for r in rnd.sample(wrong, args.noans):
        out.append({**r, "student_answer": rnd.choice(NO_ANSWER[r["language"]]),
                    "error_type": "no_answer", "ref_diagnosis": NO_ANSWER_DIAGNOSIS[r["language"]]})

    for r in rnd.sample(right, args.right):
        fmt = rnd.choice(RIGHT_FMT[r["language"]])
        if fmt.startswith("x") and r["subject"] != "math":
            fmt = RIGHT_FMT[r["language"]][0]
        out.append({**r, "student_answer": fmt.format(r["correct_answer"]).strip()})

    for r in rnd.sample([r for r in right if r["language"] == "kk"], args.kk_right):
        pre, post = rnd.choice(WRAP["kk"])
        out.append({**r, "task": pre + r["task"] + post})

    for i, r in enumerate(out):
        r["id"] = f"aug{i}"
    rnd.shuffle(out)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} строк → {args.out}")


if __name__ == "__main__":
    main()
