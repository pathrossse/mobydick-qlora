"""Run on a T4. Evaluate identical prompts with and without adapter layers."""
import json
import random
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
from recovery import fingerprint, latest
from transformers import TrainerCallback
from trl import SFTConfig, SFTTrainer

from dataset import build
from qa import BASE, generate, prompt, supported

set_seed(42)
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU runtime first.")
chunks = json.loads(Path("chunks.json").read_text())
tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForCausalLM.from_pretrained(
    BASE, device_map={"": 0}, torch_dtype=torch.float16,
    quantization_config=BitsAndBytesConfig(load_in_4bit=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16))
rows = build(model.eval(), tok, chunks)
pages = sorted({r["page"] for r in rows})
held = set(random.Random(42).sample(pages, 8))
test = [next(r for r in rows if r["page"] == p) for p in sorted(held)]
train = [r for r in rows if r["page"] not in held]
data = Dataset.from_list([
    dict(prompt=prompt(r["text"], r["instruction"]),
         completion=[dict(role="assistant", content=r["output"])]) for r in train])

model.config.use_cache = False
config = LoraConfig(
    task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
signature = fingerprint(train)
resume = latest("runs", signature)
print("Resuming from" if resume else "Starting fresh", resume or "", flush=True)


class MarkComplete(TrainerCallback):
    def on_save(self, args, state, control, **kwargs):
        path = Path(args.output_dir) / f"checkpoint-{state.global_step}"
        (path / "complete.txt").write_text(signature)
        print("Saved", path, flush=True)


trainer = SFTTrainer(callbacks=[MarkComplete()], model=model, peft_config=config, processing_class=tok, train_dataset=data,
    args=SFTConfig(output_dir="runs", max_length=1536, completion_only_loss=True,
        learning_rate=2e-4, num_train_epochs=2, per_device_train_batch_size=1,
        gradient_accumulation_steps=8, fp16=True, bf16=False, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, optim="adamw_torch", logging_steps=10, save_strategy="steps", save_steps=25,
        save_total_limit=2, report_to="none", seed=42))
model = trainer.model
model.print_trainable_parameters()
assert any(p.requires_grad for p in model.parameters())
trainer.train(resume_from_checkpoint=resume)
if trainer.state.global_step < trainer.state.max_steps:
    raise RuntimeError("Training incomplete. Rerun to resume.")
logs = [entry for entry in trainer.state.log_history if "loss" in entry]
loss = logs[-1]["loss"]
out = Path("adapter")
model.save_pretrained(out)
tok.save_pretrained(out)
model.eval()
model.config.use_cache = True
results = []
for row in test:
    msg = prompt(row["text"], row["instruction"])
    with model.disable_adapter():
        before = generate(model, tok, msg)
    after = generate(model, tok, msg)
    results.append(dict(**row, before=before, after=after))

def cell(s):
    return " ".join(s.split()).replace("|", "&#124;").replace("<", "&lt;")

def score(key):
    exact = sum(r[key] == r["output"] for r in results)
    quoted = sum(supported(r[key], r["text"]) for r in results)
    return f"{exact}/8 exact matches, {quoted}/8 verbatim spans"

report = f"""---
base_model: {BASE}
library_name: peft
pipeline_tag: text-generation
---
# Moby-Dick | Passage QA

QLoRA on {Path('words.txt').read_text()} extracted words from Herman Melville.
{len(rows)} accepted pairs from {len(chunks)} passages, {len(train)} training pairs.
Two epochs, rank 16, learning rate 0.0002. Last logged training loss {loss:.4f}.

Use the [project](https://github.com/pathrossse/mobydick-qlora) inference script
with this repository ID and a question. It retrieves a passage and checks for an exact quote.

## Eight held-out pages

Base model scored {score('before')}. Adapted model scored {score('after')}.
Both receive the same source passage. Synthetic references and quote matches
do not establish factual correctness or measure retrieval. Review evaluation.json.

Page | Question | Reference | Base | Adapted
---|---|---|---|---
"""
for r in results:
    report += str(r["page"]) + " | " + " | ".join(
        cell(r[k]) for k in ["instruction", "output", "before", "after"]) + "\n"
(out/"README.md").write_text(report)
(out/"evaluation.json").write_text(json.dumps(results, indent=2))
(out/"chunks.json").write_bytes(Path("chunks.json").read_bytes())
print(report)
Path("finished.txt").write_text(signature)
