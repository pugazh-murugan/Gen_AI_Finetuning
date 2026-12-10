"""
15 - Running Model Inference
----------------------------
Three ways to run the fine-tuned model: pipeline, manual generate(),
and streaming. Also shows the key sampling parameters.

Run:  python 15_running_model_inference.py     (after file 14)
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from transformers import (
    AutoModelForCausalLM, AutoTokenizer, TextStreamer, pipeline,
)

MODEL_DIR = "outputs/merged-model"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

# STEP 2: Load merged model + tokenizer -----------------------------------------------
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype).to(device)
model.eval()

messages = [
    {"role": "system", "content": "You are a friendly AI tutor. Answer clearly in 1-2 sentences."},
    {"role": "user", "content": "What is LoRA?"},
]

# =========================================================================
# METHOD 1: pipeline (simplest)
# =========================================================================
# STEP 3: Build a text-generation pipeline; it applies the chat template for us
pipe = pipeline("text-generation", model=model, tokenizer=tokenizer)
result = pipe(messages, max_new_tokens=80, do_sample=False)
print("PIPELINE ->", result[0]["generated_text"][-1]["content"])

# =========================================================================
# METHOD 2: manual generate() (full control)
# =========================================================================
# STEP 4: Template -> tensors ---------------------------------------------------
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(device)

# STEP 5: Generate with sampling parameters --------------------------------------
with torch.no_grad():
    out = model.generate(
        **inputs,
        max_new_tokens=100,
        do_sample=True,          # False = deterministic (greedy)
        temperature=0.7,         # lower = focused, higher = creative
        top_p=0.9,               # nucleus sampling: keep top 90% probability mass
        top_k=50,                # only consider the 50 best tokens
        repetition_penalty=1.1,  # discourage loops
    )

# STEP 6: Decode only the new tokens -------------------------------------------------
print("GENERATE ->", tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True))

# =========================================================================
# METHOD 3: streaming (token-by-token like ChatGPT)
# =========================================================================
# STEP 7: TextStreamer prints tokens as they are produced --------------------------------
print("STREAM   -> ", end="")
streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
with torch.no_grad():
    model.generate(**inputs, max_new_tokens=80, do_sample=False, streamer=streamer)
