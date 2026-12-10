"""
12 - Monitoring and Overfitting
-------------------------------
Train with validation + early stopping, then plot train vs eval loss
to detect overfitting.

Run:  python 12_monitoring_and_overfitting.py
Output: outputs/loss_curve.png, outputs/lora-adapter-best/
"""

# STEP 1: Imports ---------------------------------------------------------
import matplotlib
matplotlib.use("Agg")                    # draw to file, no display needed
import matplotlib.pyplot as plt
import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, DataCollatorForLanguageModeling,
    EarlyStoppingCallback, Trainer, TrainingArguments,
)

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
OUTPUT_DIR = "outputs/lora-adapter-best"
use_cuda = torch.cuda.is_available()

# STEP 2: Tokenizer + data (same as file 11) -----------------------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
dataset = load_dataset("json", data_files={"train": "data/train.jsonl", "validation": "data/val.jsonl"})
tokenized = dataset.map(
    lambda ex: tokenizer(tokenizer.apply_chat_template(ex["messages"], tokenize=False),
                         truncation=True, max_length=512),
    remove_columns=dataset["train"].column_names,
)

# STEP 3: Model + LoRA -------------------------------------------------------------
dtype = torch.bfloat16 if use_cuda and torch.cuda.is_bf16_supported() else (
    torch.float16 if use_cuda else torch.float32)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype)
model = get_peft_model(model, LoraConfig(
    task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.1,   # more dropout
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
))

# STEP 4: Args with eval each epoch, keep BEST checkpoint ------------------------------
args = TrainingArguments(
    output_dir="outputs/monitor-run",
    num_train_epochs=15,                       # deliberately many; early stopping will cut it
    per_device_train_batch_size=2,
    per_device_eval_batch_size=2,
    gradient_accumulation_steps=4,
    learning_rate=2e-4,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",                     # must match eval_strategy
    load_best_model_at_end=True,               # restore lowest-val-loss checkpoint
    metric_for_best_model="eval_loss",
    greater_is_better=False,
    save_total_limit=2,
    bf16=use_cuda and torch.cuda.is_bf16_supported(),
    fp16=use_cuda and not torch.cuda.is_bf16_supported(),
    report_to="none",                          # or "tensorboard": tensorboard --logdir outputs
)

# STEP 5: Early stopping - stop if val loss doesn't improve for 2 evaluations -------------
trainer = Trainer(
    model=model, args=args,
    train_dataset=tokenized["train"], eval_dataset=tokenized["validation"],
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
trainer.train()

# STEP 6: Collect the logged losses ----------------------------------------------------------
history = trainer.state.log_history
train_steps = [(h["step"], h["loss"]) for h in history if "loss" in h]
eval_steps = [(h["step"], h["eval_loss"]) for h in history if "eval_loss" in h]

# STEP 7: Plot train vs validation loss ---------------------------------------------------------
plt.figure(figsize=(8, 4))
plt.plot(*zip(*train_steps), label="train loss")
plt.plot(*zip(*eval_steps), marker="o", label="validation loss")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.title("Train vs Validation loss")
plt.tight_layout()
plt.savefig("outputs/loss_curve.png")
print("Saved plot -> outputs/loss_curve.png")

# STEP 8: Automatic overfitting hint ----------------------------------------------------------------
best_val = min(l for _, l in eval_steps)
last_val = eval_steps[-1][1]
if last_val > best_val * 1.05:
    print("OVERFITTING: validation loss went up while train loss kept falling.")
else:
    print("No clear overfitting yet.")

# STEP 9: Save best adapter ---------------------------------------------------------------------------
trainer.model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("""
READING THE CURVES
- train down, val down      -> learning well
- train down, val UP        -> overfitting: fewer epochs, more data, more dropout, lower r
- both high / flat          -> underfitting: higher LR, higher r, more epochs, better data
""")
