"""
07 - Understanding Datasets for Fine-Tuning
-------------------------------------------
Load a public HF dataset, inspect its format, convert it to chat
format and check quality (lengths, empties, duplicates).

Run:  python 07_understanding_datasets_for_fine_tuning.py
"""

# STEP 1: Imports ---------------------------------------------------------
from datasets import load_dataset
from transformers import AutoTokenizer

# STEP 2: Load a small slice of a public instruction dataset ----------------
# Alpaca format: instruction / input / output
ds = load_dataset("yahma/alpaca-cleaned", split="train[:1000]")
print(ds)
print("Columns:", ds.column_names)

# STEP 3: Look at a raw example --------------------------------------------
print("\nRAW EXAMPLE:\n", ds[0])

# STEP 4: Know the common formats ------------------------------------------
print("""
COMMON FORMATS
1. Alpaca   : {"instruction", "input", "output"}
2. ShareGPT : {"conversations": [{"from": "human", "value": ...}, {"from": "gpt", ...}]}
3. ChatML / messages : {"messages": [{"role": "user", "content": ...}, {"role": "assistant", ...}]}
   -> the modern standard, works directly with tokenizer.apply_chat_template
4. Preference: {"prompt", "chosen", "rejected"} for DPO
5. Raw text : {"text": ...} for continued pretraining
""")


# STEP 5: Convert Alpaca -> messages format ----------------------------------
def to_messages(example):
    user_text = example["instruction"]
    if example["input"]:                       # optional extra context
        user_text += "\n\n" + example["input"]
    return {
        "messages": [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": example["output"]},
        ]
    }


chat_ds = ds.map(to_messages, remove_columns=ds.column_names)
print("CONVERTED EXAMPLE:\n", chat_ds[0])

# STEP 6: Quality check - empty answers ------------------------------------
empty = sum(1 for m in chat_ds["messages"] if not m[1]["content"].strip())
print("\nEmpty answers:", empty)

# STEP 7: Quality check - duplicates ----------------------------------------
questions = [m[0]["content"] for m in chat_ds["messages"]]
print("Duplicate prompts:", len(questions) - len(set(questions)))

# STEP 8: Token length statistics (choose max_length from this) -------------
tok = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
lengths = sorted(
    len(tok.apply_chat_template(m, tokenize=True)) for m in chat_ds["messages"][:500]
)
print(f"Token length -> median {lengths[len(lengths)//2]}, "
      f"p95 {lengths[int(len(lengths)*0.95)]}, max {lengths[-1]}")

# STEP 9: Dataset rules of thumb --------------------------------------------
print("""
RULES OF THUMB
- Quality > quantity: 500-5,000 clean examples often beat 50,000 noisy ones.
- Keep the answer style consistent (tone, length, format).
- Remove duplicates, empty rows, wrong answers, personal data.
- Always hold out a validation split (10-20%).
""")
