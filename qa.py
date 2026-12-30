"""Shared chat template and evidence checks."""
BASE = "Qwen/Qwen2.5-1.5B-Instruct"
UNKNOWN = "No supported answer found."


def prompt(text, question):
    return [{"role": "system", "content":
             "Answer only with a short exact quote from the passage. "
             "If unsupported, say: " + UNKNOWN},
            {"role": "user", "content": f"Passage:\n{text}\nQuestion: {question}"}]


def supported(answer, text):
    return bool(answer.strip()) and answer.strip() in text and len(answer.split()) <= 45


def generate(model, tokenizer, messages, limit=96):
    ids = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                                        return_dict=False, return_tensors="pt").to(model.device)
    result = model.generate(ids, max_new_tokens=limit, do_sample=False,
                            pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(result[0, ids.size(1):], skip_special_tokens=True).strip()
