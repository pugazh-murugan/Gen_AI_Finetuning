"""
14 - Merge LoRA and Saving the Model
------------------------------------
Merge adapter weights into the base model -> one standalone model folder
that loads with plain AutoModelForCausalLM (no PEFT needed).

Run:  python 14_merge_lora_and_saving_model.py     (after file 11)
Output: outputs/merged-model/
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
ADAPTER_DIR = "outputs/lora-adapter"
MERGED_DIR = "outputs/merged-model"

# STEP 2: Load the base model in FULL/HALF precision (NOT 4-bit) --------------------
# Merging into a quantised model loses precision, so reload in fp16/bf16/fp32.
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype)

# STEP 3: Attach the trained LoRA adapter --------------------------------------------------
model = PeftModel.from_pretrained(base, ADAPTER_DIR)

# STEP 4: Merge: W = W + (alpha/r) * B @ A, then drop the adapter wrappers --------------------
merged = model.merge_and_unload()

# STEP 5: Save merged weights + tokenizer (safetensors format) ------------------------------------
merged.save_pretrained(MERGED_DIR, safe_serialization=True)
AutoTokenizer.from_pretrained(ADAPTER_DIR).save_pretrained(MERGED_DIR)
print(f"Merged model saved to {MERGED_DIR}")

# STEP 6: Verify it loads as a normal model -----------------------------------------------------------
check = AutoModelForCausalLM.from_pretrained(MERGED_DIR, dtype=dtype)
print("Reload OK, parameters:", sum(p.numel() for p in check.parameters()) / 1e6, "M")

# STEP 7: (Optional) Push to the Hugging Face Hub (needs `huggingface-cli login`) --------------------------
# merged.push_to_hub("your-username/my-finetuned-model")
# AutoTokenizer.from_pretrained(MERGED_DIR).push_to_hub("your-username/my-finetuned-model")

# STEP 8: (Optional) Convert to GGUF for Ollama / llama.cpp --------------------------------------------------
# git clone https://github.com/ggml-org/llama.cpp
# python llama.cpp/convert_hf_to_gguf.py outputs/merged-model --outfile model.gguf

print("""
ADAPTER vs MERGED
- Adapter only : few MB, swap many adapters on one base model.
- Merged model : full size, simplest to deploy, slightly faster inference.
""")
