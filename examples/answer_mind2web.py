"""Send only the prompt file to an explicitly selected OpenAI-compatible endpoint."""
import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def run(client, requests, model, out):
    items = list(read_jsonl(requests))
    for item in items:
        if set(item) != {"id", "prompt"}:
            raise ValueError("Only a requests.jsonl file is accepted.")
    request_ids = {item["id"] for item in items}
    if len(request_ids) != len(items):
        raise ValueError("Duplicate request IDs in requests.jsonl.")
    seen = set()
    if out.exists():
        for item in read_jsonl(out):
            if item.get("model") != model or item["id"] in seen:
                raise ValueError("Use a fresh file for each split and model.")
            if item["id"] not in request_ids:
                raise ValueError("Existing output file contains IDs not in requests.jsonl.")
            seen.add(item["id"])
    tokens = 288 if "gemini" in model.lower() else 48
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as dest:
        for item in items:
            if item["id"] in seen:
                continue
            result = client.chat.completions.create(
                model=model,
                temperature=0.0,
                max_tokens=tokens,
                messages=[{"role": "user", "content": item["prompt"]}],
            )
            if not getattr(result, "choices", None):
                raise RuntimeError(f"Empty choices returned for request {item['id']}")
            reply = result.choices[0].message.content
            if reply is None:
                raise RuntimeError(f"Missing message content for request {item['id']}")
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
