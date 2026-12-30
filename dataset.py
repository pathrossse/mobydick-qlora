"""Generate one extractive example per passage, retry and checkpoint."""
import json
from pathlib import Path
from qa import generate, supported


def build(model, tokenizer, chunks):
    cache = Path("pairs.jsonl")
    rows = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            item = json.loads(line)
            if item["id"] >= len(chunks) or chunks[item["id"]]["text"] != item["text"]:
                raise ValueError("Source changed. Clear pairs.jsonl first.")
            rows[item["id"]] = item
    for i, chunk in enumerate(chunks):
        if i in rows:
            continue
        request = ("Using only the passage below, write one specific factual question "
                   "about a named person, place or event. Answer with a short exact "
                   "contiguous quote copied from this passage. No outside facts. "
                   'Return JSON only: {"instruction":"...?", "output":"..."}\n')
        for hint in ["", "Choose a different fact. Copy the answer exactly.\n",
                     "Ask a simple who or what question with a one-word answer.\n"]:
            raw = generate(model, tokenizer, [{"role": "user", "content":
                           request + hint + chunk["text"]}], 160)
            try:
                pair = json.loads(raw[raw.index("{"):raw.rindex("}")+1])
                q, a = pair["instruction"].strip(), pair["output"].strip()
            except (ValueError, KeyError, AttributeError, TypeError):
                continue
            if q.endswith("?") and 12 <= len(q) <= 300 and supported(a, chunk["text"]):
                rows[i] = dict(id=i, **chunk, instruction=q, output=a)
                with cache.open("a") as f:
                    print(json.dumps(rows[i]), file=f)
                break
        if i % 25 == 0:
            print(i+1, "processed,", len(rows), "accepted", flush=True)
    if len(rows) < len(chunks)*0.7:
        raise RuntimeError("Low acceptance. Inspect pairs.jsonl before training.")
    return [rows[i] for i in sorted(rows)]
