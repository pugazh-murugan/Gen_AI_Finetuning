"""
11 - Fine Tune Your First LLM (Hands-on)
----------------------------------------
End-to-end LoRA fine-tuning with Hugging Face Transformers + PEFT.
Requires data/train.jsonl & data/val.jsonl  -> run file 08 first.

Run:  python 11_fine_tune_your_first_llm.py
Output: outputs/lora-adapter/
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
    Trainer, TrainingArguments,
)

# STEP 2: Settings --------------------------------------------------------
BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUTPUT_DIR = "outputs/lora-adapter"
MAX_LENGTH = 512
use_cuda = torch.cuda.is_available()

# STEP 3: Tokenizer ---------------------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# STEP 4: Load the JSONL dataset created in file 08 -----------------------------
dataset = load_dataset(
    "json", data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"}
)


# STEP 5: Tokenise: messages -> chat template text -> input_ids ------------------
def tokenize(example):
    text = tokenizer.apply_chat_template(example["messages"], tokenize=False)
    return tokenizer(text, truncation=True, max_length=MAX_LENGTH)


tokenized = dataset.map(tokenize, remove_columns=dataset["train"].column_names)

# STEP 6: Data collator pads each batch and builds labels (mlm=False = causal LM)
collator = DataCollatorForLanguageModeling(tokenizer, mlm=False)

# STEP 7: Load base model ----------------------------------------------------------
dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else (
    torch.float16 if use_cuda else torch.float32)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype)

# STEP 8: Attach LoRA adapters (only these will be trained) --------------------------
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# STEP 9: Training arguments ------------------------------------------------------------
args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    num_train_epochs=5,                  # tiny dataset -> several epochs
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,       # effective batch = 2 * 4 = 8
    learning_rate=2e-4,                  # LoRA likes a higher LR
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    weight_decay=0.01,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    save_total_limit=2,
    bf16=use_cuda and torch.cuda.is_bf16_supported(),
    fp16=use_cuda and not torch.cuda.is_bf16_supported(),
    report_to="none",                    # use "tensorboard" or "wandb" if you like
)

# STEP 10: Trainer ties everything together ---------------------------------------------------
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=tokenized["train"],
    eval_dataset=tokenized["validation"],
    data_collator=collator,
)

# STEP 11: Train! --------------------------------------------------------------------------------
trainer.train()

# STEP 12: Save ONLY the small LoRA adapter + tokenizer ------------------------------------------
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Done. Adapter saved to {OUTPUT_DIR}")
