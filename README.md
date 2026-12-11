# LLM Fine-Tuning with Hugging Face - Step by Step

One Python file per course topic. Every file is standalone and commented step by step.

**In one line:** this project teaches you how to train the model itself, not just how to ask it better questions. It takes a small LLM, fine-tunes it on your own Q&A data with LoRA, and serves it as a REST API.

## Table of contents
1. [What is this project?](#what-is-this-project)
2. [Why fine-tune?](#why-fine-tune)
3. [Why a prompt engineer needs this](#why-a-prompt-engineer-needs-this)
4. [Project files](#project-files)
5. [Pipeline](#pipeline)
6. [Quick start](#quick-start)
7. [What each file does](#what-each-file-does)
8. [Outputs](#outputs)
9. [Limitations](#limitations)
10. [Further reading](#further-reading)

---

## What is this project?

An **LLM fine-tuning learning project**. It takes a small LLM (`HuggingFaceTB/SmolLM2-135M-Instruct`), fine-tunes it on our own Q&A data and deploys it as a **REST API**. The whole workflow is covered in **16 Python files**.

- Every file is standalone, with `STEP 1, STEP 2...` comments throughout.
- Runs on CPU too (no GPU required) because the default model is small.
- Tech stack: `torch`, `transformers`, `peft` (LoRA), `datasets`, `accelerate`, `bitsandbytes` (QLoRA), `evaluate`, `matplotlib`, `fastapi`, `uvicorn`.

## Why fine-tune?

| Problem when using prompts only | What fine-tuning gives you |
|---|---|
| Every request needs a long system prompt plus few-shot examples (token cost, latency) | Behavior is baked into the model weights, so prompts stay short |
| Output style and format sometimes drift | Style, tone and JSON format stay consistent |
| Dependence on large paid API models (cost, privacy) | A small model can run on your own server; data never leaves your infrastructure |
| General models answer domain-specific questions poorly | Training on your domain data raises quality in that field |
| Tweaking prompts hits a ceiling | The model's behavior itself changes, beyond what prompting can reach |

### When to use what

| Need | Best approach |
|---|---|
| Quick experiments, simple tasks | **Prompt Engineering** |
| Frequently changing information, answers from your own documents | **RAG** |
| Consistent style/format, domain behavior, lower cost, privacy | **Fine-Tuning** |
| A production system | **Hybrid** (usually the real-world answer) |

## Why a prompt engineer needs this

In prompt engineering you change **only the model's input**. Learning fine-tuning lets you:

1. **Pick the right tool:** know which problems need a Prompt, RAG or Fine-Tuning (file 02).
2. **Understand the limits of prompting:** see where prompts fail and why.
3. **Bake prompts into the model:** turn long, repeated instructions into training data, train once, then get the same result from a short prompt.
4. **Understand chat templates, tokens and context:** these fundamentals improve how you write prompts (file 09).
5. **Treat data quality as output quality:** writing good training examples extends prompt-writing skill.
6. **Build an evaluation habit:** measure with perplexity and ROUGE instead of "it feels good" (file 13).
7. **Take models to production:** expose a model as an API that other apps can call (file 16).
8. **Grow your career:** a direct step from Prompt Engineer toward LLM Engineer / AI Engineer.

## Project files

| # | File | Topic |
|---|------|-------|
| 01 | 01_introduction_to_fine_tuning.py | Introduction to Fine Tuning |
| 02 | 02_prompt_engineering_vs_rag_vs_finetuning.py | Prompt Engineering vs RAG vs Fine-Tuning |
| 03 | 03_llm_training_pipeline.py | LLM Training Pipeline |
| 04 | 04_types_of_fine_tuning.py | Types of Fine Tuning |
| 05 | 05_hardware_and_environment_setup.py | Hardware and Environment Setup |
| 06 | 06_choosing_the_right_base_model.py | Choosing the Right Base Model |
| 07 | 07_understanding_datasets_for_fine_tuning.py | Understanding Datasets for Fine-Tuning |
| 08 | 08_creating_and_preparing_your_own_dataset.py | Creating and Preparing Your Own Dataset |
| 09 | 09_tokenization_and_chat_templates.py | Tokenization & Chat Templates |
| 10 | 10_lora_and_qlora_configuration.py | LoRA and QLoRA Configuration |
| 11 | 11_fine_tune_your_first_llm.py | Fine Tune Your First LLM (Hands-on) |
| 12 | 12_monitoring_and_overfitting.py | Monitoring and Overfitting |
| 13 | 13_evaluating_the_model.py | Evaluating the Model |
| 14 | 14_merge_lora_and_saving_model.py | Merge LoRA and Saving Model |
| 15 | 15_running_model_inference.py | Running Model Inference |
| 16 | 16_building_model_as_an_api_with_fastapi.py | Building Model as an API with FastAPI |

## Pipeline

```
Create dataset (08)
      ↓
Tokenize + Chat Template (09)
      ↓
LoRA config (10)
      ↓
Fine-tune (11)  ←→  Monitor / Overfitting (12)
      ↓
Evaluate (13)
      ↓
Merge LoRA → single model (14)
      ↓
Inference (15)
      ↓
FastAPI → API (16)
```

Files 01-07, 09, 10 are learning/demo scripts and can run in any order.
Training order: 08 -> 11 (or 12) -> 13 -> 14 -> 15 -> 16.

## Quick start
```bash
pip install -r requirements.txt
python 08_creating_and_preparing_your_own_dataset.py   # creates data/train.jsonl + data/val.jsonl
python 11_fine_tune_your_first_llm.py                  # trains LoRA adapter -> outputs/lora-adapter
python 13_evaluating_the_model.py
python 14_merge_lora_and_saving_model.py               # -> outputs/merged-model
python 16_building_model_as_an_api_with_fastapi.py     # API on :8000/docs
```

Default model: `HuggingFaceTB/SmolLM2-135M-Instruct` (very light, runs fine on CPU).
Change `BASE_MODEL` at the top of each file to use a bigger model.

## What each file does

### Part A - Foundations (01-04)

| File | What it does | Why it matters |
|---|---|---|
| **01 Introduction** | Shows how the base model answers *before* fine-tuning: loads the model, counts parameters, generates from a chat prompt | A baseline for before/after comparison; shows why we fine-tune |
| **02 Prompt vs RAG vs Fine-Tuning** | Demonstrates few-shot prompting and RAG-style context injection in code, then compares them with fine-tuning | Lets you decide which of the three to use and when |
| **03 Training Pipeline** | Shows Pre-training → SFT → Preference tuning (DPO/RLHF) and the *loss* at each stage. In SFT the loss is on answer tokens only | The big picture of how an LLM is built and where our work fits |
| **04 Types of Fine-Tuning** | Compares trainable parameter counts for Full FT, LoRA, QLoRA, Prompt Tuning and IA3 | Pick the right method for cost, memory and quality |

### Part B - Preparation (05-10)

| File | What it does | Why it matters |
|---|---|---|
| **05 Hardware & Environment** | Checks Python, OS, library versions, GPU/VRAM, bf16 support, disk space and HF login | Avoids crashes before training starts |
| **06 Choosing a Base Model** | Computes parameter count, context length and required VRAM (inference / LoRA / QLoRA / Full FT) for candidate models without downloading weights | Pick a model that fits your hardware; a wrong choice means Out-of-Memory |
| **07 Understanding Datasets** | Loads a public dataset (Alpaca), explains formats (Alpaca, ShareGPT, ChatML, Preference, Raw text), converts to `messages` format, checks quality (length, empty, duplicates) | Understanding data formats is most of the fine-tuning work |
| **08 Create Your Own Dataset** | Cleans 20 Q&A pairs (removes empties and duplicates), converts to chat format, splits 85/15 into train/validation, saves `data/train.jsonl` and `data/val.jsonl` | **The most important input.** Replace it with your own data (200+ examples for real use) |
| **09 Tokenization & Chat Templates** | Explains text → tokens → IDs, special tokens (EOS/PAD/BOS), `apply_chat_template`, `add_generation_prompt` | If training and inference formats differ, the model gets confused |
| **10 LoRA & QLoRA Config** | Shows `r`, `lora_alpha`, `lora_dropout`, `target_modules` and how to enable 4-bit NF4 quantization (QLoRA) | The key technique for fine-tuning bigger models on limited GPU memory |

### Part C - Training and evaluation (11-13)

| File | What it does | Why it matters |
|---|---|---|
| **11 Fine-Tune Your First LLM** | Loads the dataset → tokenizes → attaches LoRA adapters → runs `Trainer` (5 epochs, lr 2e-4, cosine scheduler, gradient accumulation) → saves `outputs/lora-adapter/` | **The core of the project.** The adapter is only a few MB |
| **12 Monitoring & Overfitting** | Trains up to 15 epochs, stops with Early Stopping (patience 2) when validation loss stops improving, restores the best checkpoint, plots train vs eval loss to `outputs/loss_curve.png` | With small data the model memorizes (overfitting); this detects and prevents it |
| **13 Evaluating the Model** | Compares base vs fine-tuned using Perplexity, ROUGE-L and a manual read of generated answers | Evidence that fine-tuning actually helped |

### Part D - Deployment (14-16)

| File | What it does | Why it matters |
|---|---|---|
| **14 Merge LoRA & Save** | Merges the adapter into the base model (`W = W + (alpha/r)·B·A`) and saves a standalone model in `outputs/merged-model/` that loads without PEFT (optional push to HF Hub) | Easier deployment, faster inference, one folder to share |
| **15 Running Inference** | Three ways to run the model: `pipeline`, manual `generate()`, streaming; plus sampling parameters (`temperature`, `top_p`, `max_new_tokens`) | Shows how to call the model and control its output |
| **16 FastAPI** | Loads the model once at startup and serves `GET /health` and `POST /generate` with Pydantic validation and Swagger UI (`/docs`, port 8000) | Makes the model usable from apps, websites and chatbots |

## Outputs

| Output | Location | Description |
|---|---|---|
| Training data | `data/train.jsonl`, `data/val.jsonl` | Our Q&A dataset |
| LoRA adapter | `outputs/lora-adapter/` | The small add-on weights we trained |
| Best adapter (early stopping) | `outputs/lora-adapter-best/` | Best state before overfitting |
| Loss graph | `outputs/loss_curve.png` | Train vs validation loss |
| Merged model | `outputs/merged-model/` | Full model, ready to deploy |
| REST API | `http://localhost:8000/docs` | Call the model over HTTP |

## Limitations

- The default dataset is **very small** (20 examples). It is for learning only; real use needs 200+ quality examples.
- `SmolLM2-135M` is a very small model. The goal is **understanding the process**, not top quality.
- File 16 uses plain `transformers`. Production needs vLLM / TGI, authentication, rate limiting and Docker (noted at the end of that file).
- If you need to add new information frequently, **RAG** fits better than fine-tuning.

## Further reading

Longer write-ups of this project:
- [PROJECT_SUMMARY_EN.md](PROJECT_SUMMARY_EN.md) - full summary in English
- [PROJECT_SUMMARY.md](PROJECT_SUMMARY.md) - full summary in Tamil

> **Prompt Engineering** = changing *how you ask* the model.
> **Fine-Tuning** = changing *the model itself* to suit you.
