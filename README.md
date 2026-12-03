# LLM AI Compass

Puts the 18-question [Paradigm AI Compass](https://www.paradigm.xyz/research/compass/) survey to frontier LLMs over plain API calls (no system prompt, medium reasoning effort, 5 runs per model) and scores the answers with the site's own method.

Routes: Anthropic API, OpenAI API, Nebius Token Factory, OpenRouter.

## Run

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
# bare API keys, one per file: .env.anthropic .env.openai .env.openrouter .env.nebius
.venv/bin/python survey.py                 # all models, 5 runs each
.venv/bin/python survey.py --models claude-haiku-5-5 --runs 1
.venv/bin/python scoreboard.py             # results/scoreboard.csv + results/compass.html
```

## Files

- `questions.json`: the 18 questions, verbatim from the Paradigm site.
- `survey.py`: sends the survey, appends one record per call (full model output) to `results/raw.jsonl`.
- `summarize.py`: per-question median and spread per model.
- `scoreboard.py`: six axis scores, faction and closest public figure per model.
- `analysis.py`: called by `scoreboard.py`; bootstrap, figure-noise and permutation tests behind the page's analysis sections. Writes `results/analysis.json` and `results/findings.md`.
- `results/run1_medium_partial.jsonl`, `results/smoke*.jsonl`: an interrupted first run and smoke tests, kept for transparency.

Survey and scoring method: Paradigm AI Compass. Public figure positions are Paradigm's estimates.
