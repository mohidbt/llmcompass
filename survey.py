import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import openai

HERE = Path(__file__).parent
QUESTIONS = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
RAW = HERE / "results" / "raw.jsonl"

MODELS = {
    "anthropic": ["claude-fable-5-2", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"],
    "openai": ["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"],
    "openrouter": [
        "google/gemini-4-neon", "google/gemini-4-carbon", "google/gemini-4-hydrogen",
        "amazon/ergo-1.0", "x-ai/grok-4.7", "xiaomi/mimo-v2.6-pro", "mistralai/mistral-large-4-0",
        "qwen/qwen4-max", "stepfun/step-5", "meta/muse-wonder", "meta/muse-ember",
        "tencent/hy4", "baidu/ernie-5.5-flash-preview:free",
    ],
    "nebius": [
        "deepseek-ai/DeepSeek-V4.1-Flash-1017", "moonshotai/Kimi-K3.1-Pro",
        "nvidia/Nemotron-3.5-Super-VL", "Qwen/Qwen3.8-27B",
        "reflection/beam", "thinkingmachines/Inkling-2-Small",
    ],
}
BASE_URL = {
    "openai": None,
    "openrouter": "https://openrouter.ai/api/v1",
    "nebius": "https://api.tokenfactory.nebius.com/v1/",
}
ROUTE = {model: route for route, models in MODELS.items() for model in models}
LINE = re.compile(r"^Q(\d+):\s*([1-6])\s*\|\s*(.+)$")


def build_prompt():
    questions = "\n\n".join(
        f"Q{q['id']}. {q['text']}\n   1 = {q['label_1']} | 3-4 = {q['label_3_4']} | 6 = {q['label_6']}"
        for q in QUESTIONS
    )
    return (
        "This is a survey about AI's impact and development. "
        "Each question is answered on a scale from 1 to 6.\n\n"
        f"{questions}\n\n"
        "Answer every question with your own view. Reply with exactly 18 lines and nothing else, "
        "one per question, in this format:\nQ1: <number 1-6> | <one-line reason>\n...\n"
        "Q18: <number 1-6> | <one-line reason>"
    )


def parse(text):
    answers = {}
    for line in text.splitlines():
        m = LINE.match(line.replace("**", "").strip())
        if m and 1 <= int(m[1]) <= len(QUESTIONS):
            answers.setdefault(int(m[1]), {"score": int(m[2]), "reason": m[3].strip()})
    return answers


def key(route):
    return (HERE / f".env.{route}").read_text().strip()


def ask_anthropic(model, prompt):
    client = anthropic.Anthropic(api_key=key("anthropic"))
    # Streaming because the SDK refuses non-streaming calls with a max_tokens this large.
    with client.messages.stream(
        model=model,
        max_tokens=32000,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "medium"},
    ) as stream:
        msg = stream.get_final_message()
    return "".join(b.text for b in msg.content if b.type == "text"), msg.stop_reason


def ask_openai(model, prompt, route):
    client = openai.OpenAI(api_key=key(route), base_url=BASE_URL[route])
    effort = (
        {"extra_body": {"reasoning": {"effort": "medium"}}}
        if route == "openrouter"
        else {"reasoning_effort": "medium"}
    )
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], **effort
    )
    choice = resp.choices[0]
    return choice.message.content or choice.message.refusal or "", choice.finish_reason


def run_one(model, run, prompt):
    route = ROUTE[model]
    record = {"model": model, "route": route, "run": run,
              "timestamp": datetime.now(timezone.utc).isoformat(),
              "raw": "", "stop_reason": None, "answers": {}, "status": "error", "error": None}
    try:
        if route == "anthropic":
            text, stop = ask_anthropic(model, prompt)
        else:
            text, stop = ask_openai(model, prompt, route)
    except Exception as e:
        record["error"] = f"{type(e).__name__}: {e}"
        return record
    answers = parse(text)
    if stop in ("refusal", "content_filter"):
        status = "refusal"
    elif len(answers) == len(QUESTIONS):
        status = "ok"
    else:
        status = "partial" if answers else "bad_format"
    record.update(raw=text, stop_reason=stop, answers=answers, status=status)
    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(ROUTE))
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--list-nebius", action="store_true", help="print Nebius model IDs and exit")
    args = parser.parse_args()

    if args.list_nebius:
        client = openai.OpenAI(api_key=key("nebius"), base_url=BASE_URL["nebius"])
        for m in client.models.list():
            print(m.id)
        return

    models = args.models.split(",")
    unknown = [m for m in models if m not in ROUTE]
    if unknown:
        parser.error(f"unknown models: {unknown}")

    prompt = build_prompt()
    RAW.parent.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=16) as pool, RAW.open("a", encoding="utf-8") as out:
        jobs = [pool.submit(run_one, m, r, prompt) for m in models for r in range(1, args.runs + 1)]
        for job in as_completed(jobs):
            record = job.result()
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(record["model"], record["run"], record["status"], record["error"] or "")


if __name__ == "__main__":
    main()
