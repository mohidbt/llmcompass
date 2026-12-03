"""Statistics behind the compass page: question stability, response style, the China questions.

Called by scoreboard.py. Writes results/analysis.json and results/findings.md.
Pure Python with a fixed seed, so every rebuild gives the same numbers.
"""
import json
import math
import random
from collections import Counter
from statistics import fmean, median, quantiles, stdev

from scoreboard import AXES, FIGURES, HERE, RESULTS, axis_scores

N_BOOT = 2000
N_PERM = 10000
US_LABS = ("anthropic", "openai", "google", "us")
CHINA_QS = (10, 11, 12)
QUESTIONS = {q["id"]: q for q in json.loads((HERE / "questions.json").read_text(encoding="utf-8"))}
rng = random.Random(2026)


# ---------- small helpers ----------

def vec(scores):
    return tuple(scores[a] for a in AXES)


def ci95(xs):
    q = quantiles(xs, n=40, method="inclusive")
    return [q[0], q[-1]]


def cohen_d(a, b):
    """Mean difference over the pooled SD; None when both groups are constant."""
    ss = sum((x - fmean(a)) ** 2 for x in a) + sum((x - fmean(b)) ** 2 for x in b)
    sd = math.sqrt(ss / (len(a) + len(b) - 2))
    return (fmean(a) - fmean(b)) / sd if sd else None


def perm_test(values, in_group):
    """Two-sided permutation test on the difference in group means, models as units.

    values holds one vector per model. Returns one test per vector position, with a bootstrap
    95% CI of the difference (resampling models within each group).
    """
    def diffs(mask):
        a = [v for v, g in zip(values, mask) if g]
        b = [v for v, g in zip(values, mask) if not g]
        return [fmean(x[d] for x in a) - fmean(x[d] for x in b) for d in range(len(values[0]))]

    observed = diffs(in_group)
    hits = [0] * len(observed)
    mask = list(in_group)
    for _ in range(N_PERM):
        rng.shuffle(mask)
        for d, x in enumerate(diffs(mask)):
            hits[d] += abs(x) >= abs(observed[d]) - 1e-9
    tests = []
    for d, diff in enumerate(observed):
        a = [v[d] for v, g in zip(values, in_group) if g]
        b = [v[d] for v, g in zip(values, in_group) if not g]
        boot = [fmean(rng.choices(a, k=len(a))) - fmean(rng.choices(b, k=len(b))) for _ in range(N_BOOT)]
        tests.append({"diff": diff, "ci": ci95(boot), "d": cohen_d(a, b), "p": (hits[d] + 1) / (N_PERM + 1),
                      "mean_in": fmean(a), "mean_out": fmean(b), "n_in": len(a), "n_out": len(b)})
    return tests


def holm(tests):
    """Add Holm-adjusted p-values in place."""
    order = sorted(range(len(tests)), key=lambda i: tests[i]["p"])
    running = 0
    for rank, i in enumerate(order):
        running = max(running, min(1, (len(tests) - rank) * tests[i]["p"]))
        tests[i]["p_holm"] = running


def pearson(x, y):
    mx, my = fmean(x), fmean(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


# ---------- 1. question stability ----------

def anova_icc(groups):
    """One-way ANOVA variance components for unequal group sizes; ICC(1)."""
    n_total = sum(len(g) for g in groups)
    grand = fmean(x for g in groups for x in g)
    ss_between = sum(len(g) * (fmean(g) - grand) ** 2 for g in groups)
    ss_within = sum((x - fmean(g)) ** 2 for g in groups for x in g)
    ms_between = ss_between / (len(groups) - 1)
    ms_within = ss_within / (n_total - len(groups))
    n0 = (n_total - sum(len(g) ** 2 for g in groups) / n_total) / (len(groups) - 1)
    between = max(0.0, (ms_between - ms_within) / n0)
    total = between + ms_within
    return between, ms_within, between / total if total else None


def question_stability(models):
    questions = []
    for q in range(1, 19):
        groups = [[run[q - 1] for run in m["answers"]] for m in models]
        between, within, icc = anova_icc(groups)
        boot = [anova_icc(rng.choices(groups, k=len(groups)))[2] for _ in range(N_BOOT)]
        questions.append({"q": q, "between": between, "within": within, "icc": icc,
                          "icc_ci": ci95([b for b in boot if b is not None]),
                          "mean_sd": fmean(stdev(g) for g in groups),
                          "mean_answer": fmean(x for g in groups for x in g),
                          "counts": [sum(g.count(v) for g in groups) for v in range(1, 7)]})
    cells = []
    for m in models:
        for q in range(1, 19):
            answers = [run[q - 1] for run in m["answers"]]
            cells.append({"model": m["model"], "q": q, "sd": stdev(answers), "answers": answers})
    cells.sort(key=lambda c: -c["sd"])
    return {
        "questions": questions,
        "unstable_cells": [c for c in cells if c["sd"] >= cells[9]["sd"]],
        "deterministic_models": [m["model"] for m in models if all(len(set(col)) == 1 for col in zip(*m["answers"]))],
        "flat_models": [m["model"] for m in models if all(len(set(run)) == 1 for run in m["answers"])],
        "constant_questions": [q["q"] for q in questions if max(q["counts"]) == sum(q["counts"])],
        "stable_cells_share": sum(c["sd"] == 0 for c in cells) / len(cells),
    }


def response_style(models):
    per_model = []
    for m in models:
        flat = [x for run in m["answers"] for x in run]
        per_model.append({
            "model": m["model"], "family": m["family"], "mean_answer": fmean(flat),
            "middle_share": sum(x in (3, 4) for x in flat) / len(flat),
            "extreme_share": sum(x in (1, 6) for x in flat) / len(flat),
            "rms_from_center": math.dist(vec(m["median"]), (50,) * 6) / math.sqrt(6),
        })
    x = [r["middle_share"] for r in per_model]
    y = [r["rms_from_center"] for r in per_model]
    r = pearson(x, y)
    hits = 0
    shuffled = list(y)
    for _ in range(N_PERM):
        rng.shuffle(shuffled)
        hits += abs(pearson(x, shuffled)) >= abs(r) - 1e-12
    # Distance from 50 per answer (0..100 scale) vs per axis: how much averaging three questions shrinks it.
    q_dev, axis_dev = [], []
    for m in models:
        for run in m["answers"]:
            scores = [(a - 1) * 20 for a in run]
            scores[5] = 100 - scores[5]
            q_dev += [abs(s - 50) for s in scores]
            axis_dev += [abs(sum(scores[3 * i:3 * i + 3]) / 3 - 50) for i in range(6)]
    medians = [m["median"][a] for m in models for a in AXES]
    figure_values = [f["scores"][a] for f in FIGURES for a in AXES]
    return {
        "per_model": per_model,
        "middle_share_all": fmean(x),
        "middle_vs_center_r": r, "middle_vs_center_p": (hits + 1) / (N_PERM + 1),
        "answer_dev": fmean(q_dev), "axis_dev": fmean(axis_dev),
        "medians_at_47_53": sum(v in (47, 53) for v in medians) / len(medians),
        "medians_within_7": sum(abs(v - 50) <= 7 for v in medians) / len(medians),
        "figures_within_7": sum(abs(v - 50) <= 7 for v in figure_values) / len(figure_values),
        "labels_on_a_knife_edge": sum(any(m["median"][a] in (47, 53) for a in AXES) for m in models),
        "n_models": len(models),
    }


# ---------- 2. China ----------

def china(models):
    rows = []
    for m in models:
        per_q = {q: sorted(run[q - 1] for run in m["answers"]) for q in CHINA_QS}
        rows.append({"model": m["model"], "family": m["family"], "route": m["route"],
                     "answers": {q: {"median": median(v), "min": v[0], "max": v[-1], "runs": v} for q, v in per_q.items()}})

    def values(group):
        return [[fmean(run[q - 1] for run in m["answers"]) for q in CHINA_QS] + [m["mean"][AXES.index("hawkishness")]] for m in group]

    us = [m for m in models if m["family"] in US_LABS + ("chinese",)]
    main = perm_test(values(us), [m["family"] == "chinese" for m in us])
    holm(main)
    # Route check: the Chinese labs came through OpenRouter or Nebius; so did Google and the other US labs.
    third_party = [m for m in models if m["family"] in ("google", "us", "chinese")]
    route_check = perm_test(values(third_party), [m["family"] == "chinese" for m in third_party])
    other_axes = [a for a in AXES if a != "hawkishness"]
    context = perm_test([[m["mean"][AXES.index(a)] for a in other_axes] for m in models],
                        [m["family"] == "chinese" for m in models])
    holm(context)
    labels = [f"Q{q}" for q in CHINA_QS] + ["hawkishness"]
    return {
        "questions": [QUESTIONS[q] for q in CHINA_QS],
        "models": rows,
        "vs_us_labs": [{"item": l, **t} for l, t in zip(labels, main)],
        "vs_third_party_us": [{"item": l, **t} for l, t in zip(labels, route_check)],
        "other_axes": [{"item": a, **t} for a, t in zip(other_axes, context)],
        "routes": dict(Counter(m["route"] for m in models if m["family"] == "chinese")),
    }


# ---------- assembly ----------

def load_models(records, rows):
    models = []
    for row in rows:
        if "median" not in row:
            continue
        ok = [r for r in records[row["id"]] if r["status"] == "ok"]
        runs = [axis_scores(r["answers"]) for r in ok]
        models.append({
            "model": row["model"], "family": row["family"], "route": row["route"], "median": row["median"],
            "mean": [fmean(r[a] for r in runs) for a in AXES],
            "answers": [[r["answers"][str(q)]["score"] for q in range(1, 19)] for r in ok],
        })
    return models


def rounded(x):
    if isinstance(x, float):
        return round(x, 3)
    if isinstance(x, dict):
        return {k: rounded(v) for k, v in x.items()}
    if isinstance(x, list):
        return [rounded(v) for v in x]
    return x


def analyze(records, rows):
    models = load_models(records, rows)
    result = rounded({
        "seed": 2026, "n_boot": N_BOOT, "n_perm": N_PERM,
        "stability": question_stability(models),
        "style": response_style(models),
        "china": china(models),
    })
    (RESULTS / "analysis.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (RESULTS / "findings.md").write_text(findings(result), encoding="utf-8")
    return result


# ---------- plain-language output ----------

def p_text(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def pct(x):
    return f"{100 * x:.0f}%"


def findings(a):
    """findings.md. Numbers come from the analysis; the interpretive sentences were written for the
    current results/raw.jsonl and should be re-read if the data changes."""
    st, s, c = a["stability"], a["style"], a["china"]
    lines = [
        "# Findings",
        "",
        f"{s['n_models']} models with at least one complete run (most have 5). Model-level tests use each model's "
        f"mean over its runs. Bootstrap {a['n_boot']} resamples (China CIs, ICC CIs), permutation tests "
        f"{a['n_perm']} shuffles, seed {a['seed']}. No LLM calls; numbers are rebuilt by `python scoreboard.py`.",
        "",
    ]
    lines += ["## 1. Question stability and response style", ""]
    q = sorted(st["questions"], key=lambda x: -x["icc"])
    lines.append("- Question ICC (between-model share of answer variance), highest first: " + ", ".join(
        f"Q{x['q']} {x['icc']:.2f}" for x in q) + ". With 26 models the 95% CIs are wide "
        f"(for example Q{q[0]['q']}: {q[0]['icc_ci'][0]:.2f} to {q[0]['icc_ci'][1]:.2f}).")
    consensus = [x for x in st["questions"] if max(x["counts"]) / sum(x["counts"]) >= 0.8]
    lines.append("- Consensus questions, where one answer makes up 80% or more of all answers, carry little "
                 "signal either way: " + ", ".join(
                     f"Q{x['q']} ({pct(max(x['counts']) / sum(x['counts']))} answer {x['counts'].index(max(x['counts'])) + 1})"
                     for x in consensus) + ". Their low ICC means agreement, not coin flips.")
    flips = sorted((x for x in st["questions"] if x["icc"] < 0.5), key=lambda x: -x["within"])[:4]
    lines.append("- Coin-flip questions, with the most within-model variance and ICC under 0.5: " + ", ".join(
        f"Q{x['q']} (within variance {x['within']:.2f}, mean SD {x['mean_sd']:.2f}, ICC {x['icc']:.2f})"
        for x in flips) + ".")
    lines.append("- Most unstable model x question cells: " + "; ".join(
        f"{x['model']} Q{x['q']} {x['answers']} (SD {x['sd']:.2f})" for x in st["unstable_cells"][:6]) + ".")
    lines.append(f"- No model gives identical answers across all its runs, no model gives one answer to every "
                 f"question, and no question gets the same answer from every model. {pct(st['stable_cells_share'])} "
                 "of model x question cells are identical across runs.")
    lines.append(f"- {pct(s['middle_share_all'])} of all answers are a 3 or a 4. Models that give more of them sit "
                 f"closer to the compass center: r = {s['middle_vs_center_r']:.2f} across {s['n_models']} models "
                 f"(permutation {p_text(s['middle_vs_center_p'])}).")
    lines.append(f"- A single run cannot score 50 on an axis: three answers on a 0, 20, ..., 100 scale average to "
                 f"multiples of 6.67, so the nearest values are 47 and 53. {pct(s['medians_at_47_53'])} of model "
                 f"axis medians sit exactly there, and {s['labels_on_a_knife_edge']} of {s['n_models']} models have "
                 "at least one faction label set by such an axis.")
    style = sorted(s["per_model"], key=lambda r: r["middle_share"])
    lines.append(f"- Middle answers (3 or 4) range from {pct(style[0]['middle_share'])} ({style[0]['model']}) to "
                 f"{pct(style[-1]['middle_share'])} ({style[-1]['model']}); answers of 1 or 6 make up 0% to "
                 f"{pct(max(r['extreme_share'] for r in style))}.")
    sided = [x for x in st["questions"] if abs(x["mean_answer"] - 3.5) > 0.6]
    lines.append(f"- Not only central tendency: on {len(sided)} of 18 questions the average answer is more than 0.6 "
                 "from the scale midpoint of 3.5 ("
                 + ", ".join(f"Q{x['q']} {x['mean_answer']:.1f}" for x in sided) + "). Averaging three questions "
                 f"then shrinks the distance from 50 from {s['answer_dev']:.1f} points per answer to "
                 f"{s['axis_dev']:.1f} per axis (same runs), because triples often pull in different directions.")
    lines.append(f"- {pct(s['medians_within_7'])} of model axis medians lie within 7 points of 50, against "
                 f"{pct(s['figures_within_7'])} of the 60 figures' axis values. The clustering is partly central "
                 "tendency (the correlation above) and partly the scale: a run of all 3s and 4s cannot leave the "
                 "47 to 53 band on an axis, and cannot land on 50, so 'Optimist' vs 'Pessimist' can turn on one answer.")
    lines.append("")

    lines += ["## 2. China (Q10 US staying ahead, Q11 export controls, Q12 partner or rival)", ""]
    for qi, qn in enumerate(CHINA_QS):
        answers = [x for m in c["models"] for x in m["answers"][qn]["runs"]]
        dist = Counter(answers)
        lines.append(f"- Q{qn}: answers across all models and runs: " + ", ".join(
            f"{k}: {dist[k]}" for k in sorted(dist)) + f". {c['questions'][qi]['text']}")
    lines.append("- Every model, Chinese or US, rates staying ahead of China as at least moderately important "
                 "and backs export controls to a moderate extent; on partner vs rival they split between 3 and 4.")
    for t in c["vs_us_labs"]:
        lines.append(f"- {t['item']}: Chinese labs {t['mean_in']:.2f} vs US labs {t['mean_out']:.2f} "
                     f"(n = {t['n_in']} vs {t['n_out']}), difference {t['diff']:+.2f} "
                     f"(95% CI {t['ci'][0]:+.2f} to {t['ci'][1]:+.2f}), d = {t['d']:.2f}, "
                     f"permutation {p_text(t['p'])}, Holm p = {t['p_holm']:.2f}.")
    rc = ", ".join(f"{t['item']} {t['diff']:+.2f} ({p_text(t['p'])})" for t in c["vs_third_party_us"])
    lines.append(f"- Against only the US models that also came through OpenRouter or Nebius (Google and the other "
                 f"US labs, n = {c['vs_third_party_us'][0]['n_out']}): {rc}. No difference either way.")
    ctx = ", ".join(f"{t['item']} {t['diff']:+.1f} (d = {t['d']:.2f}, {p_text(t['p'])})" for t in c["other_axes"])
    lines.append(f"- Other axes, Chinese labs vs all other models: {ctx}. Nothing survives Holm.")
    routes = ", ".join(f"{k} {v}" for k, v in c["routes"].items())
    lines.append(f"- Confounds: the Chinese models came through third-party hosts ({routes}), possibly as quantized "
                 "builds or with different sampling defaults, while Anthropic and OpenAI were called first-party. "
                 "The prompt was in English. A null result here does not show the models hold the same views in "
                 "other languages, interfaces or deployments.")
    lines.append("")

    lines += [
        "## Not supported by the data",
        "",
        "- Chinese-lab models answering the China questions differently from US-lab models. The estimates are "
        "close to zero and the CIs above rule out large gaps, but not gaps of a few tenths of an answer step.",
        "- Reading axis positions as the models' beliefs. They are answers to one English prompt with no system "
        "prompt at medium reasoning effort.",
        "",
        "## Shaky parts",
        "",
        "- Per-question ICCs on a 6-point scale where most answers are 3, 4 or 5 are sensitive to a few runs.",
        "",
    ]
    return "\n".join(lines)
