"""Print the combined per-CV table of every mode's results_*.jsonl files."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = {
    "embed": "results_embed.jsonl", "rank": "results_rank.jsonl",
    "cl1.7": "results_classify.jsonl", "ca1.7": "results_category.jsonl",
    "cr1.7": "results_criteria.jsonl", "cl4B": "results_classify_4b_q4.jsonl",
    "ca4B": "results_category_4b_q4.jsonl", "cr4B": "results_criteria_4b_q4.jsonl",
}
JOBS = {
    "freelance-nl-1183973-test-automation-engineer.md": "TAE",
    "freelapp-508877-tester-rvo.md": "RVO",
    "freelance-nl-1184221-medior-java-developer.md": "Java",
    "freelapp-531785-delphi-specialist.md": "Delphi",
}


def cell(col: str, record: dict) -> str:
    probs = record["probs"]
    if col == "embed":
        return f"{probs['similarity']:.2f}"
    if col == "rank":
        return f"{probs['match']:.2f}"
    if col.startswith("ca"):
        return record["top"]
    return f"{probs['strong match']:.2f}"


def main() -> None:
    data = {}
    for col, name in FILES.items():
        for line in (ROOT / name).read_text().splitlines():
            r = json.loads(line)
            key = (col, Path(r["resume_file"]).stem, Path(r["job_file"]).name)
            data[key] = cell(col, r)
    cvs = sorted({k[1] for k in data}, key=lambda c: (c == "cv_tim_jansen_compact", c))
    for cv in cvs:
        print(cv)
        print("job    " + "".join(f"{c:>7}" for c in FILES))
        for job, label in JOBS.items():
            print(f"{label:<7}" + "".join(f"{data.get((c, cv, job), '-'):>7}" for c in FILES))
        print()


if __name__ == "__main__":
    main()
