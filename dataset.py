"""Generate one extractive example per passage, retry and checkpoint."""
import json
from pathlib import Path
from qa import supported


def build(model, tokenizer, chunks):
    cache = Path("pairs.jsonl")
    rows = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            item = json.loads(line)
            if item["id"] >= len(chunks) or chunks[item["id"]]["text"] != item["text"]:
                raise ValueError("Source changed. Clear pairs.jsonl first.")
            rows[item["id"]] = item
    pending = [i for i in range(len(chunks)) if i not in rows]
    for start in range(0, len(pending), 12):
        batch = pending[start:start+12]
        answers = [evidence(chunks[i]["text"]) for i in batch]
        for hint in ["Write one specific factual question", "Write a short who or what question"]:
            if not batch:
                break
            questions = ask(model, tokenizer, [chunks[i]["text"] for i in batch], answers, hint)
            for i, q, a in zip(batch, questions, answers):
                if 12 <= len(q) <= 300 and q.endswith("?") and supported(a, chunks[i]["text"]):
                    rows[i] = dict(id=i, **chunks[i], instruction=q, output=a)
                    with cache.open("a") as f:
                        print(json.dumps(rows[i]), file=f)
            batch = [i for i in batch if i not in rows]
            answers = [evidence(chunks[i]["text"]) for i in batch]
        print(min(start+12, len(pending)), "processed,", len(rows), "accepted", flush=True)
    if len(rows) < len(chunks)*0.7:
        raise RuntimeError("Low acceptance. Inspect pairs.jsonl before training.")
    return [rows[i] for i in sorted(rows)]


def evidence(text):
    import re
    sentences = re.split(r"(?<=[.!?])\s+", text)
    spans = [s for s in sentences if 6 <= len(s.split()) <= 35]
    if spans:
        return max(spans, key=lambda s: (bool(re.search(r"\s[A-Z][a-z]+", s)),
                                         -abs(len(s.split())-16)))
    return " ".join(text.split()[:30])


def ask(model, tokenizer, passages, answers, hint):
    prompts = [tokenizer.apply_chat_template([dict(role="user", content=(
        f"{hint} about a person, object or event using only this passage. "
        "The supplied answer must directly answer your question. No outside knowledge. "
        "Return only a question ending with a question mark.\n"
        f"Passage: {text}\nAnswer: {answer}\nQuestion:"))],
        tokenize=False, add_generation_prompt=True)
        for text, answer in zip(passages, answers)]
    side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                       return_tensors="pt").to(model.device)
    tokenizer.padding_side = side
    ids = model.generate(**inputs, do_sample=False, max_new_tokens=55,
                         temperature=None, top_p=None, top_k=None)
    texts = tokenizer.batch_decode(ids[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return [s.strip().removeprefix("Question:").strip().strip('"').split("\n")[0] for s in texts]
