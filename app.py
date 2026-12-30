"""Run as a CLI with an adapter ID and question, or launch Gradio."""
import json
import os
import sys
from functools import lru_cache
from pathlib import Path

from qa import BASE, UNKNOWN, generate, prompt, supported


@lru_cache(maxsize=1)
def load(repo):
    import torch
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    from sklearn.feature_extraction.text import TfidfVectorizer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = Path(repo) if Path(repo).is_dir() else Path(snapshot_download(repo))
    chunks = json.loads((folder / "chunks.json").read_text())
    index = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    matrix = index.fit_transform(r["text"] for r in chunks)
    tok = AutoTokenizer.from_pretrained(folder)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype, device_map={"": device})
    return chunks, index, matrix, tok, PeftModel.from_pretrained(base, folder).eval()


def answer(question, repo):
    if not question.strip() or len(question) > 350:
        return "Enter a question of 1 to 350 characters.", ""
    chunks, index, matrix, tok, model = load(repo)
    scores = (matrix @ index.transform([question]).T).toarray().ravel()
    for i in scores.argsort()[::-1][:2]:
        if scores[i] < 0.08:
            break
        row = chunks[i]
        quote = generate(model, tok, prompt(row["text"], question))
        if supported(quote, row["text"]):
            return quote, f"PDF page {row['page']}\n\n{row['text']}"
    return UNKNOWN, ""


if __name__ == "__main__":
    if len(sys.argv) >= 3:
        print(*answer(" ".join(sys.argv[2:]), sys.argv[1]), sep="\n")
    else:
        import gradio as gr
        repo = os.environ.get("ADAPTER_ID") or Path("model_id.txt").read_text().strip()
        load(repo)
        gr.Interface(lambda q: answer(q, repo),
            inputs=gr.Textbox(label="Ask about the novel", max_lines=3),
            outputs=[gr.Textbox(label="Quoted answer"), gr.Textbox(label="Evidence", lines=9)],
            title="Moby-Dick • A reader’s companion",
            description="Compare each answer with the source. A matching quote can still be irrelevant.",
            examples=[["Who is the captain of the Pequod?"], ["What is the color of Moby Dick?"]],
            flagging_mode="never").launch(share=os.environ.get("DEMO_SHARE") == "1")
