import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent
N = 18

records = defaultdict(list)
for line in (HERE / "results" / "raw.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    records[r["model"]].append(r)

header = ["model", "ok_runs", "refusals", "bad_format_questions", "errors"]
header += [f"q{q}_{s}" for q in range(1, N + 1) for s in ("median", "range")]
rows = []
for model, runs in records.items():
    answered = [r for r in runs if r["status"] in ("ok", "partial", "bad_format")]
    row = [
        model,
        sum(r["status"] == "ok" for r in runs),
        sum(r["status"] == "refusal" for r in runs),
        sum(N - len(r["answers"]) for r in answered),
        sum(r["status"] == "error" for r in runs),
    ]
    for q in range(1, N + 1):
        scores = [r["answers"][str(q)]["score"] for r in runs if str(q) in r["answers"]]
        row += [median(scores), f"{min(scores)}-{max(scores)}"] if scores else ["", ""]
    rows.append(row)

with (HERE / "results" / "summary.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(header)
    writer.writerows(rows)
