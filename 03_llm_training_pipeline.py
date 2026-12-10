"""
03 - LLM Training Pipeline
--------------------------
Pretraining -> Supervised Fine-Tuning (SFT) -> Preference tuning (DPO/RLHF)
We show the *loss* of each stage on a tiny example.

Run:  python 03_llm_training_pipeline.py
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)

# =========================================================================
# STAGE 1: PRE-TRAINING  (next-token prediction on huge raw text)
# =========================================================================
# STEP 2: Tokenize raw text ------------------------------------------------
text = "Fine-tuning adapts a pretrained model to a specific task."
enc = tokenizer(text, return_tensors="pt")

# STEP 3: For causal LMs, labels = input_ids. The model shifts them by one
#         internally, so token t is used to predict token t+1.
out = model(**enc, labels=enc["input_ids"])
print(f"[Pretraining-style] loss on raw text: {out.loss.item():.3f}")

# =========================================================================
# STAGE 2: SFT  (instruction following; loss only on the ANSWER tokens)
# =========================================================================
# STEP 4: Build a chat example --------------------------------------------
messages = [
    {"role": "user", "content": "What is SFT?"},
    {"role": "assistant", "content": "Supervised fine-tuning on instruction/answer pairs."},
]

# STEP 5: Tokenize prompt-only and full conversation ----------------------
prompt_ids = tokenizer.apply_chat_template(
    messages[:-1], add_generation_prompt=True, return_tensors="pt", return_dict=True
)["input_ids"]
full_ids = tokenizer.apply_chat_template(
    messages, return_tensors="pt", return_dict=True
)["input_ids"]

# STEP 6: Mask the prompt part with -100 (ignored by the loss) ------------
labels = full_ids.clone()
labels[:, : prompt_ids.shape[1]] = -100
out = model(input_ids=full_ids, labels=labels)
print(f"[SFT] loss on assistant tokens only: {out.loss.item():.3f}")

# =========================================================================
# STAGE 3: PREFERENCE TUNING (DPO / RLHF)
# =========================================================================
# STEP 7: Data format = prompt + chosen (good) + rejected (bad) -----------
preference_example = {
    "prompt": "Explain overfitting.",
    "chosen": "Overfitting is when a model memorises training data and fails on new data.",
    "rejected": "Overfitting is when the model is too small.",
}
print("[Preference data example]", preference_example)

# STEP 8: Summary ----------------------------------------------------------
print("""
PIPELINE SUMMARY
1. Pretraining : trillions of tokens, learns language + world knowledge (very expensive)
2. SFT         : 1k-100k curated examples, learns to follow instructions   <-- we do this
3. Alignment   : DPO/RLHF on preference pairs, learns what humans prefer   (optional)
""")
