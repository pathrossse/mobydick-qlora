# Moby-Dick | A reader’s companion

[Open the training notebook in Colab](https://colab.research.google.com/github/pathrossse/mobydick-qlora/blob/main/train.ipynb) · [Source PDF](https://www.planetebook.com/free-ebooks/moby-dick.pdf)

Ask a factual question about Herman Melville’s novel and inspect the quoted answer against the retrieved PDF page. The project combines supervised fine-tuning of Qwen2.5-1.5B-Instruct with TF-IDF passage retrieval. The small model keeps CPU inference possible on a Gradio Space.

## Reproduce the experiment

1. Select a T4 GPU in Colab. Save a copy in Drive, run setup and allow Drive access. Run extraction next. If the download fails, place the linked PDF in My Drive → mobydick-qlora → run-01 as novel.pdf. Extraction must exceed 100,000 words.
2. Run generation and training. PyPDFLoader and RecursiveCharacterTextSplitter retain physical page numbers. For each passage the generator selects an answer span, preferring moderate-length sentences with proper nouns. Qwen writes a question conditioned on that answer and the passage in batches of twelve. Failed validation triggers a retry. Long sentences may yield partial spans. Inspect pairs.jsonl for ambiguous questions. The run stops below 70% acceptance.
3. Review the comparison and CLI smoke test. Pairs, checkpoints and the final adapter persist in My Drive → mobydick-qlora → run-01. After a disconnect, run the cells again from the top with the same account. The trainer saves every 25 optimizer steps, keeps two checkpoints and selects the latest complete one matching the training data. A completed evaluation skips retraining. Earlier runs stored only on a lost runtime cannot be recovered. Stop at the first failed cell and inspect its error above the wrapper message.
4. For publication, grant the notebook access to a Hugging Face write token named HF_TOKEN in Colab Secrets. Run the last cell once. It creates public model and Space repositories named mobydick-qlora under your account. It stops on name conflicts. If only the Space upload failed, inspect the existing repositories before retrying.
5. Open the printed Space URL after the build finishes. Try “Who commands the Pequod?” and compare the quote with the displayed passage.

## Experiment

The base weights use 4-bit NF4 with double quantization. LoRA targets the four attention projections at rank 16 with alpha 32 and dropout 0.05. TRL SFTTrainer applies completion-only loss for two epochs at 2e-4 with an effective batch size of eight on one GPU.

The Colab T4 extraction produced **213,824 words and 847 passages**. All 847 passages yielded accepted examples, including nine cached pairs from the initial joint question-and-answer generator. The remaining examples used answer-first generation. The training split contained 839 examples. The adapter had 4,358,144 trainable parameters.

| Logged step | Training loss |
| --- | ---: |
| 10 | 0.3721 |
| 80 | 0.0798 |
| 150 | 0.0438 |

The run reached at least step 153 of 210. These intermediate losses are not test scores. Final evaluation and public Hub links are unverified.

 Training writes a model card in adapter/README.md with loss, dataset counts and eight side-by-side answers. See adapter/evaluation.json for full evidence. Eight entire pages are excluded from training. Both models receive the same passage and question with greedy decoding. Exact match against a synthetic reference can penalize valid alternatives. Verbatim span rate measures copying, not relevance. Neither metric evaluates retrieval.

## Local inference

Use Python 3.11 and a compatible PyTorch installation. For CPU inference only, install the following in a fresh environment and replace OWNER with the publishing account.

```bash
pip install torch transformers==4.55.4 peft==0.17.1 accelerate==1.10.1 scikit-learn gradio==5.49.1
python app.py OWNER/mobydick-qlora "Who commands the Pequod?"
ADAPTER_ID=OWNER/mobydick-qlora python app.py
```

Alternatively, pass the local adapter directory. The demo tries the two highest scoring passages above the similarity threshold and abstains when neither produces a supported span. It can miss paraphrases or return an irrelevant quotation. Always inspect the evidence.

Run the offline checks with `python -m unittest -v`. They exercise text cleanup, evidence validation, input handling, retries and caching with mocked generation. They do not measure model quality.
