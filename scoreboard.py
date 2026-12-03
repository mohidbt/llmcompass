"""Score every model's survey runs with Paradigm's AI Compass method.

Writes results/scoreboard.csv, results/scoreboard.json and results/compass.html,
plus results/analysis.json and results/findings.md through analysis.py.
"""
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

HERE = Path(__file__).parent
RESULTS = HERE / "results"
AXES = ["transformation", "benefit", "pace", "hawkishness", "concentration", "handover"]
STATUSES = ["ok", "bad_format", "partial", "refusal", "error"]
FIGURES = json.loads((HERE / "figures.json").read_text(encoding="utf-8"))
NAMES = {"reflection/beam": "beam-1.0"}
FAMILY = {
    "google": "google",
    "moonshotai": "chinese", "deepseek-ai": "chinese", "xiaomi": "chinese", "qwen": "chinese",
    "stepfun": "chinese", "tencent": "chinese", "baidu": "chinese",
    "amazon": "us", "x-ai": "us", "meta": "us", "thinkingmachines": "us", "reflection": "us", "nvidia": "us",
    "mistralai": "eu",
}
FAMILY_ORDER = ["anthropic", "openai", "google", "us", "chinese", "eu"]


def js_round(x):
    """Math.round from JS: halves go up, unlike Python's round()."""
    return math.floor(x + 0.5)


def axis_scores(answers):
    v = [(answers[str(q)]["score"] - 1) * 20 for q in range(1, 19)]
    v[5] = 100 - v[5]  # Q6 is reversed
    return {axis: js_round(sum(v[3 * i:3 * i + 3]) / 3) for i, axis in enumerate(AXES)}


def quadrant(x, y, names):
    if x == 50 and y == 50:
        return "Centered"
    if x == 50 or y == 50:
        return "Mixed"
    return names[(0 if y > 50 else 2) + (1 if x > 50 else 0)]


def faction(s):
    return [
        quadrant(s["transformation"], s["benefit"], ["Incrementalist", "Optimist", "Skeptic", "Pessimist"]),
        quadrant(s["pace"], s["hawkishness"], ["Pacer", "Racer", "Decelerationist", "Accelerationist"]),
        quadrant(100 - s["concentration"], s["handover"], ["Singletonist", "Evolutionist", "Institutionalist", "Decentralist"]),
    ]


def median_scores(runs):
    return {axis: js_round(median(run[axis] for run in runs)) for axis in AXES}


def match(a, b):
    distance = math.sqrt(sum((a[axis] - b[axis]) ** 2 for axis in AXES))
    return js_round(100 - distance / math.sqrt(6))


def family(model, route):
    if route in ("anthropic", "openai"):
        return route
    return FAMILY[model.split("/")[0].lower()]


def summarize(model, records):
    route = records[0]["route"]
    counts = Counter(r["status"] for r in records)
    runs = [axis_scores(r["answers"]) for r in records if r["status"] == "ok"]
    row = {
        "model": NAMES.get(model, model.split("/")[-1].removesuffix(":free").lower()),
        "id": model,
        "route": route,
        "family": family(model, route),
        "n_runs": len(runs),
        "status": {s: counts[s] for s in STATUSES},
    }
    if not runs:
        declined = counts["bad_format"] + counts["refusal"]
        row["note"] = f"declined {declined}/{len(records)}"
        return row
    med = median_scores(runs)
    ranked = sorted(FIGURES, key=lambda f: -match(med, f["scores"]))
    row.update(
        median=med,
        min={axis: min(run[axis] for run in runs) for axis in AXES},
        max={axis: max(run[axis] for run in runs) for axis in AXES},
        labels=faction(med),
        faction=", ".join(faction(med)),
        closest={"name": ranked[0]["name"], "match": match(med, ranked[0]["scores"])},
        furthest={"name": ranked[-1]["name"], "match": match(med, ranked[-1]["scores"])},
    )
    return row


def write_csv(rows, path):
    header = ["model", "route", "n_runs", *STATUSES, *AXES, *(f"{a}_range" for a in AXES),
              "faction", "closest", "closest_pct", "furthest", "furthest_pct"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for r in rows:
            line = [r["model"], r["route"], r["n_runs"], *r["status"].values()]
            if "median" in r:
                line += [r["median"][a] for a in AXES]
                line += [f"{r['min'][a]}-{r['max'][a]}" for a in AXES]
                line += [r["faction"], r["closest"]["name"], r["closest"]["match"],
                         r["furthest"]["name"], r["furthest"]["match"]]
            else:
                line += [""] * 12 + [r["note"], "", "", "", ""]
            writer.writerow(line)


def main():
    records = defaultdict(list)
    for line in (RESULTS / "raw.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            records[r["model"]].append(r)

    rows = sorted((summarize(m, recs) for m, recs in records.items()),
                  key=lambda r: (FAMILY_ORDER.index(r["family"]), r["model"]))

    write_csv(rows, RESULTS / "scoreboard.csv")
    data = {"models": rows, "figures": FIGURES}
    (RESULTS / "scoreboard.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    from analysis import analyze  # imported here because analysis imports this module
    stats = analyze(records, rows)

    # "</" is escaped so the inlined JSON can never close the <script> tag.
    def inline(obj):
        return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

    page = (HERE / "compass_template.html").read_text(encoding="utf-8")
    page = page.replace("__DATA__", inline(data)).replace("__ANALYSIS__", inline(stats))
    (RESULTS / "compass.html").write_text(page, encoding="utf-8")
    # GitHub Pages serves the repo root, so also write a full document there.
    head, body = page.split("<main>", 1)
    (HERE / "index.html").write_text(
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"{head}</head>\n<body>\n<main>{body}</body>\n</html>\n", encoding="utf-8")

    for r in rows:
        print(f"{r['model']:28} {r['n_runs']}  {r.get('faction', r.get('note'))}")


if __name__ == "__main__":
    main()
