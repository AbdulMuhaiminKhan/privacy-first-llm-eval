"""Write docs/data/exam.js: the handbook and the ten questions visitors can answer on the results page.

    python scripts/build_exam.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# A mix: the two questions all three models missed in the JSON run, three that one of them missed, five they all got.
PICKED = ["q15", "q07", "q23", "q58", "q25", "q14", "q20", "q59", "q27", "q35"]


def main() -> None:
    questions = {}
    for line in (ROOT / "data/questions.jsonl").read_text(encoding="utf-8").splitlines():
        q = json.loads(line)
        questions[q["id"]] = q
    source = (ROOT / "data/sample/handbook_source.txt").read_text(encoding="utf-8")
    pages = [page.strip() for page in source.split("=== PAGE ===") if page.strip()]
    exam = {
        "pages": pages,
        "questions": [
            {
                "id": q["id"],
                "question": q["question"],
                "answer": q["expected_answer"],
                "answerable": q.get("answerable", True),
                "keywords": q["expected_keywords"],
            }
            for q in (questions[i] for i in PICKED)
        ],
    }
    text = json.dumps(exam, ensure_ascii=False, indent=1)
    (ROOT / "docs/data/exam.js").write_text(f"export default {text};\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
