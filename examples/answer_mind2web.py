"""Send only the prompt file to an explicitly selected OpenAI-compatible endpoint."""
import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def run(client, requests, model, out):
    seen = set()
    if out.exists():
        for item in read_jsonl(out):
            if item["model"] != model or item["id"] in seen:
                raise ValueError("Use a fresh file for each split and model.")
            seen.add(item["id"])
    tokens = 288 if "gemini" in model.lower() else 48
    with out.open("a", encoding="utf-8") as dest:
        for item in read_jsonl(requests):
            if set(item) != {"id", "prompt"}:
                raise ValueError("Only a requests.jsonl file is accepted.")
            if item["id"] in seen:
                continue
            result = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_tokens=tokens,
                messages=[{"role": "user", "content": item["prompt"]}],
            )
            reply = result.choices[0].message.content or ""
            dest.write(
                json.dumps({"id": item["id"], "model": model, "reply": reply}, ensure_ascii=False)
                + "\n"
            )
            dest.flush()
            seen.add(item["id"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-url", required=True, help="Explicit API base URL for this run")
    args = p.parse_args()
    from openai import OpenAI

    run(OpenAI(base_url=args.base_url), args.requests, args.model, args.out)


if __name__ == "__main__":
    main()
