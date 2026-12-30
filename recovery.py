"""Resume only a completed checkpoint from the same training dataset."""
import hashlib
import json
from pathlib import Path


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def latest(folder, signature):
    candidates = []
    for path in Path(folder).glob("checkpoint-*"):
        step = path.name.split("-")[-1]
        if not step.isdigit() or not (path / "complete.txt").is_file():
            continue
        if (path / "complete.txt").read_text() != signature:
            raise RuntimeError("Training data changed. Use a fresh Drive run folder.")
        required = ["adapter_model.safetensors", "adapter_config.json", "optimizer.pt",
                    "scheduler.pt", "trainer_state.json", "rng_state.pth"]
        if all((path / name).is_file() and (path / name).stat().st_size for name in required):
            candidates.append((int(step), str(path)))
    return max(candidates, default=(0, None))[1]
