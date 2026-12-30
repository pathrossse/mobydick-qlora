# Moby-Dick | A reader’s companion

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pathrossse/mobydick-qlora/blob/main/train.ipynb) [![Gradio Demo](https://img.shields.io/badge/Gradio-Live%20Demo-orange)](https://huggingface.co/spaces/pathrossse/mobydick-qlora) [![Hugging Face Model](https://img.shields.io/badge/Hugging%20Face-Model-yellow)](https://huggingface.co/pathrossse/mobydick-qlora)

[Open the Gradio Space](https://huggingface.co/spaces/pathrossse/mobydick-qlora) · [Model card](https://huggingface.co/pathrossse/mobydick-qlora) · [Compare all eight answers](results/README.md)

Ask a question about Herman Melville’s *Moby-Dick*. The reader searches 847 passages from the [source PDF](https://www.planetebook.com/free-ebooks/moby-dick.pdf), generates an answer with Qwen2.5-1.5B-Instruct and the trained LoRA adapter, and checks that the quote appears in the retrieved text. The evidence panel shows the PDF page and passage.

Try **What ship responded to the Pequod’s signal in the Jeroboam’s Story?** The live Space returned **Jeroboam of Nantucket** with evidence on PDF page 479. If Hugging Face displays a content notice, select **View content** to open the app.

## Submission links

| Deliverable | Access |
| --- | --- |
| Gradio demo | [Public Hugging Face Space](https://huggingface.co/spaces/pathrossse/mobydick-qlora) · [Hosted source](https://huggingface.co/spaces/pathrossse/mobydick-qlora/tree/main) |
| LoRA adapter | [Model repository](https://huggingface.co/pathrossse/mobydick-qlora) · [Weights, 17.5 MB](https://huggingface.co/pathrossse/mobydick-qlora/resolve/main/adapter_model.safetensors) · [Adapter configuration](https://huggingface.co/pathrossse/mobydick-qlora/blob/main/adapter_config.json) |
| Training | [Run in Colab](https://colab.research.google.com/github/pathrossse/mobydick-qlora/blob/main/train.ipynb) · [Notebook](train.ipynb) · [Trainer](train.py) |
| Evaluation | [Side-by-side report](results/README.md) · [Raw records](results/evaluation.json) · [Published results](https://huggingface.co/pathrossse/mobydick-qlora#eight-held-out-pages) |
| Evidence | [Source passages](https://huggingface.co/pathrossse/mobydick-qlora/resolve/main/chunks.json) · [PDF extraction](prepare.py) · [Pair generation](dataset.py) |
| Alternative demo | [Run a temporary Gradio session in Colab](https://colab.research.google.com/github/pathrossse/mobydick-qlora/blob/main/demo.ipynb) · [Inference code](app.py) |

The Space runs on shared ZeroGPU hardware and may queue requests. The Colab demo uses the public adapter and requires no training or write token. Its temporary link expires when the tunnel or runtime stops.

## Final training results

| Run detail | Value |
| --- | --- |
| Source | 213,824 extracted words across 847 passages |
| Dataset | 847 accepted pairs, 839 for training and 8 held out by page |
| Base model | [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| Hardware and method | Colab T4, QLoRA with 4-bit NF4 and double quantization |
| LoRA | Rank 16, alpha 32, dropout 0.05 on query, key, value and output projections |
| Training | 2 epochs, learning rate 0.0002, effective batch size 8 |
| Last logged training loss | **0.0427** |

| Held-out metric | Base | Fine-tuned |
| --- | ---: | ---: |
| Exact reference match | 0/8 | **6/8 (75%)** |
| Verbatim span | 0/8 | **7/8 (87.5%)** |

Both models received the same passage and question. Exact matches reward agreement with synthetic labels. A verbatim span can be irrelevant. These measures cover eight examples and do not measure retrieval accuracy. For example, the temporary demo returned a passage about the Jeroboam when asked who commanded the Pequod. Inspect the evidence before relying on a quote.

## Reproduce the experiment

1. Select a T4 GPU in Colab. Save a copy in Drive, run setup and allow Drive access. Run extraction next. If the download fails, place the linked PDF in My Drive → mobydick-qlora → run-01 as novel.pdf. Extraction must exceed 100,000 words.
2. Run generation and training. PyPDFLoader and RecursiveCharacterTextSplitter retain physical page numbers. For each passage the generator selects an answer span, preferring moderate-length sentences with proper nouns. Qwen writes a question conditioned on that answer and the passage in batches of twelve. Failed validation triggers a retry. Long sentences may yield partial spans. Inspect pairs.jsonl for ambiguous questions. The run stops below 70% acceptance.
3. Review the comparison and CLI smoke test. Pairs, checkpoints and the final adapter persist in My Drive → mobydick-qlora → run-01. After a disconnect, run the cells again from the top with the same account. The trainer saves every 25 optimizer steps, keeps two checkpoints and selects the latest complete one matching the training data. A completed evaluation skips retraining. Earlier runs stored only on a lost runtime cannot be recovered. Stop at the first failed cell and inspect its error above the wrapper message.
4. Stop here to inspect the trained model. Publication is optional. The existing public repositories are already linked above. For a new account, enable a write token named HF_TOKEN in Colab Secrets and run the final cell. Do not commit the token.
5. For manual deployment, create a public Gradio Space with ZeroGPU. Use Python 3.12 and Gradio 6.34.0. Copy app.py and qa.py, then upload [requirements-space.txt](requirements-space.txt) as requirements.txt. Set ADAPTER_ID if using a different public adapter.

## Local inference

Use Python 3.11 and a compatible PyTorch installation. For CPU inference only, install the following in a fresh environment.

```bash
pip install torch transformers==4.55.4 peft==0.17.1 accelerate==1.10.1 scikit-learn gradio==5.49.1
python app.py pathrossse/mobydick-qlora "What ship responded to the Pequod’s signal in the Jeroboam’s Story?"
ADAPTER_ID=pathrossse/mobydick-qlora python app.py
```

Alternatively, pass the local adapter directory. The demo tries the two highest scoring passages above the similarity threshold and abstains when neither produces a supported span. It can miss paraphrases or return an irrelevant quotation. Always inspect the evidence.

Run the offline checks with `python -m unittest -v`. They exercise text cleanup, evidence validation, input handling, checkpoint selection, retries and caching with mocked generation. They do not measure model quality.
