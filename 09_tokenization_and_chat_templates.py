"""
09 - Tokenization & Chat Templates Explained
--------------------------------------------
See exactly how text becomes token ids and how a chat is formatted.

Run:  python 09_tokenization_and_chat_templates.py
"""

# STEP 1: Imports ---------------------------------------------------------
from transformers import AutoTokenizer

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

# STEP 2: Text -> tokens -> ids ---------------------------------------------
text = "Fine-tuning is fun!"
tokens = tokenizer.tokenize(text)
ids = tokenizer.encode(text)
print("Tokens :", tokens)
print("IDs    :", ids)
print("Decoded:", tokenizer.decode(ids))

# STEP 3: Special tokens (EOS marks end, PAD fills batches) -----------------
print("\nEOS:", tokenizer.eos_token, "| PAD:", tokenizer.pad_token, "| BOS:", tokenizer.bos_token)
if tokenizer.pad_token is None:               # many Llama models have no pad token
    tokenizer.pad_token = tokenizer.eos_token  # common fix

# STEP 4: Chat messages -----------------------------------------------------
messages = [
    {"role": "system", "content": "You are a helpful tutor."},
    {"role": "user", "content": "What is LoRA?"},
    {"role": "assistant", "content": "LoRA trains small adapter matrices."},
]

# STEP 5: Apply the chat template (text view) --------------------------------
formatted = tokenizer.apply_chat_template(messages, tokenize=False)
print("\nFORMATTED TRAINING TEXT:\n", formatted)

# STEP 6: Inference version: add_generation_prompt=True appends the assistant
#         header so the model knows it must answer next.
inference_text = tokenizer.apply_chat_template(
    messages[:-1], tokenize=False, add_generation_prompt=True
)
print("INFERENCE PROMPT:\n", inference_text)

# STEP 7: Padding & truncation for batches ------------------------------------
batch = tokenizer(
    ["short text", "a much longer piece of text for padding demo"],
    padding=True, truncation=True, max_length=16, return_tensors="pt",
)
print("Batch input_ids:\n", batch["input_ids"])
print("Attention mask :\n", batch["attention_mask"], "(0 = padding, ignored)")

# STEP 8: Labels for training (-100 = ignore in the loss) ----------------------
labels = batch["input_ids"].clone()
labels[batch["attention_mask"] == 0] = -100
print("Labels:\n", labels)

print("""
KEY RULES
- ALWAYS use the SAME chat template at training and inference time.
- Each model family has its own template - never hand-write <|im_start|> tags.
- Pick max_length from your data statistics (see file 07).
""")
