"""Проверка: пустой/мусорный контекст не гоняет модель и не виснет.

    python bench/empty_context.py [url]
"""
import sys, time, requests

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000") + "/tutor"

CASES = [
    ("task пустая строка", dict(subject="math", language="ru", task="", correct_answer="5", student_answer="5")),
    ("task только пробелы", dict(subject="math", language="ru", task="   \n\t  ", correct_answer="5", student_answer="5")),
    ("task отсутствует", dict(subject="math", language="ru", correct_answer="5", student_answer="5")),
    ("всё пустое", dict(subject="", language="", task="", correct_answer="", student_answer="")),
    ("всё null", {"subject": None, "language": None, "task": None, "correct_answer": None, "student_answer": None}),
    ("task=None явно", dict(subject="math", language="ru", task=None, correct_answer="5", student_answer="5")),
    ("task огромный мусор", dict(subject="math", language="ru", task="а" * 5000, correct_answer="5", student_answer="5")),
    ("task один символ", dict(subject="math", language="ru", task=".", correct_answer="5", student_answer="5")),
    ("пустое тело запроса", {}),
]

print(f"{'тест':30s} {'код':>5s} {'время':>7s}  diagnosis")
worst = 0.0
for name, body in CASES:
    t = time.time()
    try:
        r = requests.post(URL, json=body, timeout=35)
        dt = time.time() - t
        worst = max(worst, dt)
        diag = ""
        try:
            diag = r.json().get("diagnosis", "")[:60]
        except Exception:
            diag = r.text[:60]
        print(f"{name:30s} {r.status_code:5d} {dt:6.2f}s  {diag}")
    except requests.exceptions.Timeout:
        dt = time.time() - t
        worst = max(worst, dt)
        print(f"{name:30s} {'TIMEOUT':>5s} {dt:6.2f}s  !!! завис дольше 35с")

print(f"\nхудшее время: {worst:.2f}s (лимит жюри: 30с)")
