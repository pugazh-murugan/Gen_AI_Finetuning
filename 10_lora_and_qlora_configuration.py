"""
10 - LoRA and QLoRA Configuration
---------------------------------
Shows every important LoRA knob, and how to switch to QLoRA (4-bit).
`build_model()` is reused conceptually in file 11.

Run:  python 10_lora_and_qlora_configuration.py
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"

# STEP 2: LoRA hyper-parameters ---------------------------------------------
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,
    r=16,                 # rank: adapter size (8-64). Higher = more capacity, more memory
    lora_alpha=32,        # scaling factor; common rule: alpha = 2 * r
    lora_dropout=0.05,    # regularisation against overfitting
    bias="none",          # do not train bias terms
    target_modules=[      # which Linear layers get adapters
        "q_proj", "k_proj", "v_proj", "o_proj",      # attention
        "gate_proj", "up_proj", "down_proj",         # MLP
    ],
)


# STEP 3: Build the model (QLoRA when use_qlora=True and GPU present) ---------
def build_model(use_qlora: bool):
    if use_qlora and torch.cuda.is_available():
        # 3a. 4-bit quantisation config (NF4 = best 4-bit type for LLM weights)
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,          # quantise the quant constants too
            bnb_4bit_compute_dtype=torch.bfloat16,   # compute in bf16 for speed/stability
        )
        # 3b. Load the base model in 4-bit
        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL, quantization_config=bnb, device_map="auto"
        )
        # 3c. Prepare for k-bit training (casts norms, enables grad checkpoint hooks)
        model = prepare_model_for_kbit_training(model)
    else:
        if use_qlora:
            print("(!) No CUDA GPU -> QLoRA unavailable, falling back to plain LoRA")
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype)
    # 3d. Attach LoRA adapters
    return get_peft_model(model, lora_config)


# STEP 4: Find linear layer names for ANY model (to set target_modules) --------
base = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
linear_names = sorted({n.split(".")[-1] for n, m in base.named_modules()
                       if isinstance(m, torch.nn.Linear)})
print("Linear layers available as target_modules:", linear_names)
del base

# STEP 5: Build and inspect ---------------------------------------------------
model = build_model(use_qlora=True)
model.print_trainable_parameters()

print("""
TUNING TIPS
- Underfitting? raise r (32/64), add more target_modules, raise learning rate.
- Overfitting? lower r, raise lora_dropout, fewer epochs, more data.
- Memory tight? QLoRA + gradient checkpointing + smaller batch.
- LoRA learning rate is higher than full FT: 1e-4 to 3e-4 is typical.
""")
