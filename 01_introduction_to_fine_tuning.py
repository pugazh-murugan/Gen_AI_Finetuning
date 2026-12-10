"""
01 - Introduction to Fine Tuning
--------------------------------
Goal: see what a *base* instruct model does BEFORE fine-tuning,
so we understand why we fine-tune (style, domain knowledge, format).

Run:  python 01_introduction_to_fine_tuning.py
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# STEP 2: Choose a small base model (works on CPU/Colab/small GPU) --------
BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"

# STEP 3: Load tokenizer (text -> token ids) ------------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# STEP 4: Load the pretrained model ---------------------------------------
# dtype: bfloat16/float16 on GPU saves memory, float32 on CPU is safest
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype).to(device)

# STEP 5: Count the parameters (these are the "weights" fine-tuning changes)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model: {BASE_MODEL} | parameters: {n_params/1e6:.1f}M | device: {device}")

# STEP 6: Build a chat prompt using the model's chat template -------------
messages = [
    {"role": "system", "content": "You are a helpful AI tutor."},
    {"role": "user", "content": "Explain LoRA fine-tuning in 2 lines."},
]
prompt = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True
)

# STEP 7: Tokenize and generate -------------------------------------------
inputs = tokenizer(prompt, return_tensors="pt").to(device)
with torch.no_grad():
    output_ids = model.generate(**inputs, max_new_tokens=100, do_sample=False)

# STEP 8: Decode only the NEW tokens (skip the prompt) --------------------
new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
print("\nBase model answer:\n", tokenizer.decode(new_tokens, skip_special_tokens=True))

# STEP 9: Key ideas -------------------------------------------------------
print("""
WHAT IS FINE-TUNING?
- Start from a pretrained model (already knows language).
- Continue training on YOUR small dataset so it learns your
  style / domain / output format.
- Needs far less data + compute than pretraining.

WHEN TO FINE-TUNE?
- Consistent tone/format, domain jargon, structured output,
  smaller cheaper model that behaves like a bigger one.
""")
