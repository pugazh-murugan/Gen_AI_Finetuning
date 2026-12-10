"""
13 - Evaluating the Model
-------------------------
Compare BASE vs FINE-TUNED model with:
 (a) perplexity on validation data   (b) ROUGE-L vs reference answers
 (c) eyeballing generated answers (always do this!)

Run:  python 13_evaluating_the_model.py     (after file 11)
"""

# STEP 1: Imports ---------------------------------------------------------
import math
import torch
import evaluate
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ADAPTER_DIR = "outputs/lora-adapter"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

# STEP 2: Load tokenizer and validation data -----------------------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
val = load_dataset("json", data_files="data/val.jsonl")["train"]

# STEP 3: Load base model and the fine-tuned (base + adapter) model ---------------------
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype).to(device)
tuned = PeftModel.from_pretrained(
    AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype), ADAPTER_DIR
).to(device)
base.eval(); tuned.eval()


# STEP 4: Perplexity = exp(average loss) on the full chat text -----------------------------
@torch.no_grad()
def perplexity(model):
    losses = []
    for ex in val:
        text = tokenizer.apply_chat_template(ex["messages"], tokenize=False)
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
        losses.append(model(**enc, labels=enc["input_ids"]).loss.item())
    return math.exp(sum(losses) / len(losses))


print(f"Perplexity  base: {perplexity(base):.2f} | fine-tuned: {perplexity(tuned):.2f}  (lower = better)")


# STEP 5: Generate an answer for a prompt ------------------------------------------------------
@torch.no_grad()
def answer(model, messages):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(**enc, max_new_tokens=80, do_sample=False)
    return tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


# STEP 6: ROUGE-L between generated answers and the reference answers ---------------------------
rouge = evaluate.load("rouge")
refs, base_preds, tuned_preds = [], [], []
for ex in val:
    prompt_msgs = ex["messages"][:-1]            # system + user
    refs.append(ex["messages"][-1]["content"])   # gold assistant answer
    base_preds.append(answer(base, prompt_msgs))
    tuned_preds.append(answer(tuned, prompt_msgs))

print("ROUGE-L base      :", round(rouge.compute(predictions=base_preds, references=refs)["rougeL"], 3))
print("ROUGE-L fine-tuned:", round(rouge.compute(predictions=tuned_preds, references=refs)["rougeL"], 3))

# STEP 7: Side-by-side manual inspection ---------------------------------------------------------------
for i in range(min(3, len(refs))):
    print(f"\nQ : {val[i]['messages'][1]['content']}")
    print(f"REF   : {refs[i]}")
    print(f"BASE  : {base_preds[i]}")
    print(f"TUNED : {tuned_preds[i]}")

print("""
EVALUATION TIPS
- Metrics are only a proxy: read real outputs.
- Keep a test set the model never saw during training or tuning.
- For open-ended tasks use LLM-as-judge or human review.
- Check for regressions (does it still answer general questions?).
""")
