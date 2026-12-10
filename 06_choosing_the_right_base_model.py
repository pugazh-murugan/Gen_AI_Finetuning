"""
06 - Choosing the Right Base Model
----------------------------------
Compare candidate models: parameter count, context length and the VRAM
you need for inference / LoRA / QLoRA / full fine-tuning.
Only config.json is downloaded, not the weights.

Run:  python 06_choosing_the_right_base_model.py
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from transformers import AutoConfig, AutoModelForCausalLM

# STEP 2: Candidate models (edit freely; gated ones need HF login) ---------
CANDIDATES = [
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "HuggingFaceTB/SmolLM2-360M-Instruct",
    "HuggingFaceTB/SmolLM2-1.7B-Instruct",
    "microsoft/Phi-3-mini-4k-instruct",
    "meta-llama/Llama-3.2-3B-Instruct",   # gated: accept license on the HF page
]


# STEP 3: Count parameters WITHOUT loading weights (meta device) ------------
def count_params(config):
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    return sum(p.numel() for p in model.parameters())


# STEP 4: Rough memory formulas (GB) ---------------------------------------
def vram_estimates(n_params):
    gb = 1024**3
    return {
        "inference fp16": n_params * 2 / gb,
        "QLoRA (4-bit)": n_params * 0.5 / gb * 1.5,   # + adapters/activations overhead
        "LoRA fp16": n_params * 2 / gb * 1.3,
        "Full FT (Adam)": n_params * 16 / gb,         # weights+grads+optimizer states
    }


# STEP 5: Loop through candidates and print a table -------------------------
print(f"{'model':<40}{'params':>9}{'ctx':>8}{'infer':>8}{'QLoRA':>8}{'LoRA':>8}{'Full':>8}")
for name in CANDIDATES:
    try:
        cfg = AutoConfig.from_pretrained(name)
        n = count_params(cfg)
        v = vram_estimates(n)
        ctx = getattr(cfg, "max_position_embeddings", "?")
        print(f"{name:<40}{n/1e9:>8.2f}B{ctx:>8}"
              f"{v['inference fp16']:>8.1f}{v['QLoRA (4-bit)']:>8.1f}"
              f"{v['LoRA fp16']:>8.1f}{v['Full FT (Adam)']:>8.1f}")
    except Exception as e:
        print(f"{name:<40} skipped ({type(e).__name__}: gated/offline?)")

# STEP 6: Selection checklist ----------------------------------------------
print("""
HOW TO CHOOSE
1. Size   : start small (0.5B-3B) to iterate fast, scale up only if quality is low.
2. Type   : pick an *-Instruct/chat model for chat tasks; base model for continued pretraining.
3. License: check commercial use (Apache-2.0/MIT easiest; Llama/Gemma have custom terms).
4. Language: multilingual needs (Tamil/Hindi) -> Gemma, Llama 3.x, Sarvam/AI4Bharat.
5. Context: long documents need bigger max_position_embeddings.
6. Hardware: pick from the VRAM columns above (GB).
""")
