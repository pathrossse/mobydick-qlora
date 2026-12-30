"""Publish only the completed adapter and demo source."""
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copy
from huggingface_hub import HfApi


def publish(token, *, space_only=False):
    api = HfApi(token=token)
    owner = api.whoami()["name"]
    repo = f"{owner}/mobydick-qlora"
    if space_only:
        files = set(api.list_repo_files(repo))
        if not {"adapter_model.safetensors", "adapter_config.json", "chunks.json"} <= files:
            raise RuntimeError("The public adapter is incomplete.")
    else:
        for name in ["adapter_model.safetensors", "adapter_config.json", "evaluation.json",
                     "README.md", "chunks.json"]:
            if not (Path("adapter") / name).is_file():
                raise FileNotFoundError(name)
        print(api.create_repo(repo, private=False))
        api.upload_folder(repo_id=repo, folder_path="adapter")
    print("Model available at https://huggingface.co/" + repo)
    with TemporaryDirectory() as directory:
        root = Path(directory)
        for name in ["qa.py", "app.py"]:
            copy(Path(__file__).resolve().parent / name, root)
        (root/"model_id.txt").write_text(repo)
        copy(Path(__file__).resolve().with_name("requirements-space.txt"), root / "requirements.txt")
        (root/"README.md").write_text(f"""---
title: Moby Dick Reader
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: app.py
models:
  - {repo}
---
[Adapter and evaluation](https://huggingface.co/{repo})
""")
        try:
            print(api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware="zero-a10g", private=False))
        except Exception as exc:
            if getattr(getattr(exc, "response", None), "status_code", None) != 402:
                raise
            print("Space creation blocked by billing. The model is available. "
                  "Open https://colab.research.google.com/github/pathrossse/mobydick-qlora/blob/main/demo.ipynb "
                  "for a temporary demo. No Space was created.")
            return False
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=directory)
