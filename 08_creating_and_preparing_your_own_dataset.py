"""
08 - Creating and Preparing Your Own Dataset
--------------------------------------------
Builds data/train.jsonl and data/val.jsonl used by files 11-16.
REPLACE the RAW_DATA list with your own Q&A pairs (aim for 200+ for real use).

Run:  python 08_creating_and_preparing_your_own_dataset.py
"""

# STEP 1: Imports ---------------------------------------------------------
import json
import os
from datasets import Dataset

# STEP 2: Your raw data: (question, answer) pairs -----------------------------
RAW_DATA = [
    ("What is fine-tuning?", "Fine-tuning continues training a pretrained model on your own data so it learns a specific task or style."),
    ("What is LoRA?", "LoRA freezes the base model and trains small low-rank adapter matrices, so only a tiny fraction of parameters change."),
    ("What is QLoRA?", "QLoRA is LoRA on top of a 4-bit quantized base model, which cuts GPU memory a lot."),
    ("What is a token?", "A token is a small piece of text, like a word or sub-word, that the model reads as a number."),
    ("What is overfitting?", "Overfitting is when the model memorizes training data and performs badly on new data."),
    ("What is a chat template?", "A chat template formats system, user and assistant messages into the exact text layout the model was trained on."),
    ("What is RAG?", "RAG retrieves relevant documents and adds them to the prompt so the model can answer with fresh or private facts."),
    ("What is an epoch?", "An epoch is one full pass over the entire training dataset."),
    ("What is learning rate?", "Learning rate controls how big each weight update step is during training."),
    ("What is batch size?", "Batch size is how many examples the model processes before updating its weights."),
    ("What is perplexity?", "Perplexity measures how surprised the model is by text; lower means a better language model fit."),
    ("What is gradient accumulation?", "It sums gradients over several small batches before one update, simulating a larger batch size on limited memory."),
    ("What is quantization?", "Quantization stores weights with fewer bits, like 4-bit instead of 16-bit, to save memory."),
    ("What is a LoRA rank?", "Rank r sets the size of the adapter matrices; higher r means more capacity and more trainable parameters."),
    ("Why merge LoRA weights?", "Merging adds the adapter into the base weights so you get one standalone model for fast deployment."),
    ("What is FastAPI used for?", "FastAPI lets you expose your model as a REST API so apps can call it over HTTP."),
    ("What is Hugging Face Hub?", "It is a platform to host and share models, datasets and demos."),
    ("What is a validation set?", "A validation set is held-out data used to check that the model generalizes and to detect overfitting."),
    ("What is SFT?", "Supervised fine-tuning trains the model on prompt and answer pairs so it learns to follow instructions."),
    ("What is DPO?", "DPO trains a model on chosen versus rejected answers to match human preferences without a reward model."),
]

SYSTEM_PROMPT = "You are a friendly AI tutor. Answer clearly in 1-2 sentences."


# STEP 3: Clean the data (strip spaces, drop empties and duplicates) ----------
def clean(pairs):
    seen, out = set(), []
    for q, a in pairs:
        q, a = q.strip(), a.strip()
        if q and a and q.lower() not in seen:
            seen.add(q.lower())
            out.append((q, a))
    return out


pairs = clean(RAW_DATA)
print("Examples after cleaning:", len(pairs))

# STEP 4: Convert to the chat "messages" format -------------------------------
records = [
    {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": q},
            {"role": "assistant", "content": a},
        ]
    }
    for q, a in pairs
]

# STEP 5: Build a HF Dataset and split train/validation (85/15) ----------------
ds = Dataset.from_list(records).shuffle(seed=42)
split = ds.train_test_split(test_size=0.15, seed=42)
train_ds, val_ds = split["train"], split["test"]
print(f"Train: {len(train_ds)} | Validation: {len(val_ds)}")

# STEP 6: Save as JSONL (one JSON object per line) ----------------------------
os.makedirs("data", exist_ok=True)
for name, d in [("train", train_ds), ("val", val_ds)]:
    with open(f"data/{name}.jsonl", "w", encoding="utf-8") as f:
        for row in d:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
print("Saved -> data/train.jsonl, data/val.jsonl")

# STEP 7: (Optional) push to the Hugging Face Hub -----------------------------
# from datasets import DatasetDict
# DatasetDict({"train": train_ds, "validation": val_ds}).push_to_hub("your-username/my-dataset")

# STEP 8: Sanity check - print one sample --------------------------------------
print("\nSample:\n", json.dumps(train_ds[0], indent=2, ensure_ascii=False))
