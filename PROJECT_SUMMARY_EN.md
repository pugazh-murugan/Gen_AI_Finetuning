# Gen AI Fine-Tuning Project – Full Summary (English)

## 1. What Is This Project?

This is an **LLM fine-tuning learning project**. It takes a small LLM (`HuggingFaceTB/SmolLM2-135M-Instruct`), fine-tunes it on our own Q&A data, and deploys it as a **REST API**. The whole workflow is covered step by step in **16 Python files**.

- Every file is standalone, with `STEP 1, STEP 2...` comments throughout.
- It runs on CPU too, with no GPU required, because the model is small.
- Tech stack: `torch`, `transformers`, `peft` (LoRA), `datasets`, `accelerate`, `bitsandbytes` (QLoRA), `evaluate`, `matplotlib`, `fastapi`, `uvicorn`.

**In one line:** *It teaches you how to train the model itself, not just how to ask it better questions.*

---

## 2. Why Fine-Tune? (Project-Level Reasons)

| Problem when using prompts only | What fine-tuning gives you |
|---|---|
| Every request needs a long system prompt plus few-shot examples, which costs tokens and adds latency | The behavior is baked into the model weights, so prompts stay short |
| Output style and format sometimes drift | Style, tone and JSON format stay consistent |
| Dependence on large paid API models (cost, privacy) | A small model can run on your own server, and data never leaves your infrastructure |
| General models answer domain-specific questions poorly | Training on your domain data raises quality in that field |
| Tweaking prompts hits a ceiling | The model's behavior itself changes, beyond what prompting can reach |

---

## 3. Why Does a Prompt Engineer Need This?

In prompt engineering we change **only the model's input**. Learning fine-tuning lets you:

1. **Pick the right tool:** you can tell which problems need a Prompt, which need RAG, and which need Fine-Tuning (file 02).
2. **Understand the limits of prompting:** you see where prompts fail and why.
3. **Bake prompts into the model:** turn long, repeated instructions into training data, train once, then get the same result from a short prompt.
4. **Understand chat templates, tokens and context:** these fundamentals directly improve how you write prompts (file 09).
5. **Treat data quality as output quality:** writing good training examples is a natural extension of prompt-writing skill.
6. **Build an evaluation habit:** instead of "it feels good", you measure with perplexity and ROUGE (file 13).
7. **Take models to production:** you can expose a model as an API that other apps can use (file 16).
8. **Grow your career:** it is a direct step from Prompt Engineer toward LLM Engineer or AI Engineer.

### When to Use What

| Need | Best approach |
|---|---|
| Quick experiments, simple tasks | **Prompt Engineering** |
| Frequently changing information, answers from your own documents | **RAG** |
| Consistent style/format, domain behavior, lower cost, privacy | **Fine-Tuning** |
| A production system combining all three | **Hybrid** (usually the real-world answer) |

---

## 4. Project Pipeline (Full Flow)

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

**Training order:** `08 → 11 (or 12) → 13 → 14 → 15 → 16`
**Learning/demo files (any order):** 01–07, 09, 10

---

## 5. What Each File Does (Detail)

### Part A – Foundations (01–04)

| File | What it does | Why it matters |
|---|---|---|
| **01 Introduction** | Shows how the base model answers *before* fine-tuning. Loads the model, counts parameters, and generates from a chat prompt | You need a baseline for before/after comparison, and it shows why we fine-tune |
| **02 Prompt vs RAG vs Fine-Tuning** | Demonstrates few-shot prompting and RAG-style context injection in code, then compares them with fine-tuning | Lets you decide which of the three to use and when |
| **03 Training Pipeline** | Shows the stages Pre-training → SFT → Preference tuning (DPO/RLHF) and the *loss* at each. In SFT the loss is computed on answer tokens only | The big picture of how an LLM is built and where our work fits |
| **04 Types of Fine-Tuning** | Compares how many parameters are trained in Full FT, LoRA, QLoRA, Prompt Tuning and IA3 | Helps you pick the right method for cost, memory and quality |

### Part B – Preparation (05–10)

| File | What it does | Why it matters |
|---|---|---|
| **05 Hardware & Environment** | Checks Python, OS, library versions, GPU/VRAM, bf16 support, disk space and HF login | Avoids "why is it crashing?" problems before training starts |
| **06 Choosing a Base Model** | Computes parameter count, context length and required VRAM (inference / LoRA / QLoRA / Full FT) for several candidate models, without downloading weights | Picks a model that fits your hardware. A wrong choice means Out-of-Memory |
| **07 Understanding Datasets** | Loads a public dataset (Alpaca), explains formats (Alpaca, ShareGPT, ChatML, Preference, Raw text), converts to `messages` format and checks quality (length, empty, duplicates) | Understanding data formats is about 80% of fine-tuning work |
| **08 Create Your Own Dataset** | Cleans 20 Q&A pairs (removes empties and duplicates), converts them to chat format, splits 85/15 into train/validation and saves `data/train.jsonl` and `data/val.jsonl` | **The most important input of the project.** Replace it with your own data (200+ examples for real use) |
| **09 Tokenization & Chat Templates** | Explains text → tokens → IDs, special tokens (EOS/PAD/BOS), `apply_chat_template` and `add_generation_prompt` | If training and inference formats differ, the model gets confused. This is the part most directly useful to a prompt engineer |
| **10 LoRA & QLoRA Config** | Shows the hyper-parameters `r`, `lora_alpha`, `lora_dropout`, `target_modules`, and how to enable 4-bit NF4 quantization (QLoRA) | The key technique for fine-tuning larger models on limited GPU memory |

### Part C – Training and Evaluation (11–13)

| File | What it does | Why it matters |
|---|---|---|
| **11 Fine-Tune Your First LLM** | Loads the dataset → tokenizes → attaches LoRA adapters → runs `Trainer` (5 epochs, lr 2e-4, cosine scheduler, gradient accumulation) → saves **`outputs/lora-adapter/`** | **The core of the project.** This is where the model actually learns. The adapter is only a few MB |
| **12 Monitoring & Overfitting** | Trains up to 15 epochs, stops with **Early Stopping** (patience 2) when validation loss stops improving, restores the best checkpoint and plots train vs eval loss (`outputs/loss_curve.png`) | With small data the model memorizes (overfitting). This detects and prevents it |
| **13 Evaluating the Model** | Compares the base and fine-tuned models using **Perplexity**, **ROUGE-L** and a manual read of generated answers | Evidence that fine-tuning actually helped. Measurement instead of gut feeling |

### Part D – Deployment (14–16)

| File | What it does | Why it matters |
|---|---|---|
| **14 Merge LoRA & Save** | Merges the adapter into the base model (`W = W + (alpha/r)·B·A`) and saves a standalone model in `outputs/merged-model/` that loads without PEFT (optionally pushes to HF Hub) | Easier deployment, faster inference, and one folder you can share |
| **15 Running Inference** | Three ways to run the model: `pipeline`, manual `generate()` and streaming. Also covers sampling parameters such as `temperature`, `top_p`, `max_new_tokens` | Shows how to call the model and control its output |
| **16 FastAPI** | Loads the model once at startup and serves `GET /health` and `POST /generate`. Includes Pydantic validation and Swagger UI (`/docs`, port 8000) | Makes the model usable from apps, websites and chatbots. This moves the project from "demo" to "product" |

---

## 6. Outputs You Get at the End

| Output | Location | Description |
|---|---|---|
| Training data | `data/train.jsonl`, `data/val.jsonl` | Our Q&A dataset |
| LoRA adapter | `outputs/lora-adapter/` | The small add-on weights we trained |
| Best adapter (early stopping) | `outputs/lora-adapter-best/` | The best state before overfitting |
| Loss graph | `outputs/loss_curve.png` | Train vs validation loss |
| Merged model | `outputs/merged-model/` | The full model, ready to deploy |
| REST API | `http://localhost:8000/docs` | Call the model over HTTP |

---

## 7. How to Run (Quick Start)

```bash
pip install -r requirements.txt
python 08_creating_and_preparing_your_own_dataset.py   # create data
python 11_fine_tune_your_first_llm.py                  # train LoRA
python 13_evaluating_the_model.py                      # evaluate
python 14_merge_lora_and_saving_model.py               # merge
python 16_building_model_as_an_api_with_fastapi.py     # API (port 8000)
```

To change the base model, edit the `BASE_MODEL` value at the top of each file.

---

## 8. Limitations to Keep in Mind

- The default dataset is **very small** (20 examples). It is for learning only. Real use needs at least 200+ quality examples.
- `SmolLM2-135M` is a very small model. The goal is **understanding the process**, not top quality.
- File 16 uses plain `transformers`. Production needs vLLM / TGI, authentication, rate limiting and Docker (noted at the end of that file).
- If you need to add new information frequently, **RAG** fits better than fine-tuning.

---

## 9. TL;DR

> **Prompt Engineering** = changing *how you ask* the model.
> **Fine-Tuning** = changing *the model itself* to suit you.
>
> This project walks the full cycle on a small model: dataset preparation, LoRA training, evaluation, merging and API deployment. It helps move a Prompt Engineer toward an **LLM Engineer** role.
