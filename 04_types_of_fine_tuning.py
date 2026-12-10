"""
04 - Types of Fine Tuning
-------------------------
Compare how many parameters are TRAINED in each method:
Full fine-tuning, LoRA, QLoRA, Prompt tuning, IA3.

Run:  python 04_types_of_fine_tuning.py
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from transformers import AutoModelForCausalLM
from peft import (
    LoraConfig, PromptTuningConfig, IA3Config,
    TaskType, get_peft_model,
)

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


# STEP 2: Helper to load a fresh model each time ---------------------------
def fresh_model():
    return AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)


def count(model):
    """Return (trainable, total) parameter counts."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def report(name, model):
    t, total = count(model)
    print(f"{name:<28} trainable = {t:>12,}  ({100*t/total:6.3f}% of {total:,})")


# STEP 3: FULL fine-tuning - every weight is updated -----------------------
report("Full fine-tuning", fresh_model())

# STEP 4: LoRA - freeze the model, train small low-rank matrices -----------
lora_cfg = LoraConfig(
    task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
    target_modules=["q_proj", "v_proj"],
)
report("LoRA (r=8, q,v)", get_peft_model(fresh_model(), lora_cfg))

# STEP 5: Prompt tuning - learn only a few "virtual token" embeddings ------
pt_cfg = PromptTuningConfig(task_type=TaskType.CAUSAL_LM, num_virtual_tokens=20)
report("Prompt tuning (20 tokens)", get_peft_model(fresh_model(), pt_cfg))

# STEP 6: IA3 - learn tiny scaling vectors on attention/FFN activations ----
ia3_cfg = IA3Config(
    task_type=TaskType.CAUSAL_LM,
    target_modules=["k_proj", "v_proj", "down_proj"],
    feedforward_modules=["down_proj"],
)
report("IA3", get_peft_model(fresh_model(), ia3_cfg))

# STEP 7: QLoRA = LoRA + 4-bit quantised frozen base (needs NVIDIA GPU) ----
print("""
QLoRA: same LoRA adapters, but the frozen base model is loaded in 4-bit
(BitsAndBytesConfig load_in_4bit=True, nf4) -> 3-4x less VRAM. See file 10.

CHEAT SHEET
- Full FT      : best quality, huge VRAM (weights+grads+optimizer ~16 bytes/param)
- LoRA         : ~0.1-1% params, near full-FT quality, mergeable   <-- most popular
- QLoRA        : LoRA on 4-bit base, fine-tune 7B on a 16-24GB GPU
- Prompt/IA3   : tiny, but weaker on hard tasks
- Also: SFT (instructions), DPO (preferences), continued pretraining (new domain text)
""")
