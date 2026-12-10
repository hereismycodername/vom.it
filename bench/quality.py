"""Насколько ответы похожи на эталон из CSV, отдельно по языкам. Для сравнения моделей.

    python -m bench.quality out/bench_v1.json out/bench_v2.json

Это не оценка судьи: считается только близость текста к ref_diagnosis / ref_hints / ref_check.
"""
import csv
import difflib
import json
import sys
from pathlib import Path

from app.tutor import split_hints

ROOT = Path(__file__).resolve().parent.parent


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.lower(), b.lower(), autojunk=False).ratio()


def main() -> None:
    with open(ROOT / "data" / "check.csv", encoding="utf-8") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    for path in sys.argv[1:]:
        answers = json.load(open(path, encoding="utf-8"))["answers"]
        print(path)
        for lang in ("ru", "kk"):
            diag, hints, check = [], [], []
            for a in answers:
                r, x = rows[str(a["id"])], a["answer"]
                if r["language"] != lang:
                    continue
                diag.append(sim(x["diagnosis"], r["ref_diagnosis"]))
                ref = split_hints(r["ref_hints"])
                # каждому эталонному шагу — самый близкий из ответа
                hints.append(sum(max(sim(h, g) for g in x["hint_steps"]) for h in ref) / len(ref))
                check.append(sim(x["check_question"], r["ref_check"]))
            if not diag:
                continue
            n = len(diag)
            print(f"  {lang} ({n}): диагноз {100 * sum(v >= .8 for v in diag) / n:.0f}% близки | "
                  f"шаги {100 * sum(hints) / n:.0f}% | вопрос {100 * sum(check) / n:.0f}%")


if __name__ == "__main__":
    main()
