"""
05 - Hardware and Environment Setup
-----------------------------------
Checks your machine (GPU, VRAM, libraries, disk, HF login) before training.

Setup commands (run in terminal first):
    python -m venv .venv && source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
    pip install -r requirements.txt
    huggingface-cli login                                   # needed for gated models / pushing

Run:  python 05_hardware_and_environment_setup.py
"""

# STEP 1: Imports ---------------------------------------------------------
import platform
import shutil
import sys
from importlib import metadata

import torch

# STEP 2: Python + OS ------------------------------------------------------
print("Python  :", sys.version.split()[0])
print("OS      :", platform.platform())

# STEP 3: Library versions (missing ones are flagged) ----------------------
for lib in ["torch", "transformers", "datasets", "peft", "accelerate",
            "bitsandbytes", "evaluate", "fastapi", "uvicorn"]:
    try:
        print(f"{lib:<14}:", metadata.version(lib))
    except metadata.PackageNotFoundError:
        print(f"{lib:<14}: NOT INSTALLED  (pip install {lib})")

# STEP 4: GPU detection ----------------------------------------------------
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        vram = p.total_memory / 1024**3
        print(f"GPU {i}   : {p.name} | VRAM {vram:.1f} GB | compute {p.major}.{p.minor}")
    print("bf16 supported:", torch.cuda.is_bf16_supported())
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
elif torch.backends.mps.is_available():
    print("Apple Silicon GPU (MPS) available - fine for small models; no bitsandbytes/QLoRA.")
    vram_gb = 0
else:
    print("No GPU found -> CPU only (OK for 0.5B demo, slow for bigger). Try free Google Colab T4.")
    vram_gb = 0

# STEP 5: Recommend what you can train -------------------------------------
print("\nRECOMMENDATION")
if vram_gb >= 24:
    print("- QLoRA up to ~13B, LoRA up to ~7B")
elif vram_gb >= 16:
    print("- QLoRA 7B, LoRA 1-3B")
elif vram_gb >= 8:
    print("- QLoRA 3B-7B (tight), LoRA <=1.5B")
else:
    print("- Use SmolLM2-135M / 360M for learning, or rent a cloud GPU")

# STEP 6: Disk space (models + checkpoints are big) ------------------------
free_gb = shutil.disk_usage(".").free / 1024**3
print(f"\nFree disk: {free_gb:.1f} GB (keep >= 20 GB)")

# STEP 7: Hugging Face login status ----------------------------------------
try:
    from huggingface_hub import whoami
    print("HF user  :", whoami()["name"])
except Exception:
    print("HF user  : not logged in (run `huggingface-cli login`)")
