"""
02 - Prompt Engineering vs RAG vs Fine-Tuning
---------------------------------------------
Three ways to customise an LLM. This file demonstrates the first two
in code and prints a comparison for the third.

Run:  python 02_prompt_engineering_vs_rag_vs_finetuning.py
"""

# STEP 1: Imports ---------------------------------------------------------
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch.nn.functional as F

BASE_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

# STEP 2: Load model once and write a small helper -----------------------
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=dtype).to(device)


def chat(messages, max_new_tokens=120):
    """Send chat messages to the model and return the answer text."""
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    return tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)


# =========================================================================
# APPROACH 1: PROMPT ENGINEERING  (no training, change only the input)
# =========================================================================
# STEP 3: Few-shot prompt - show examples of the style we want ------------
few_shot = [
    {"role": "system", "content": "Answer in exactly one short sentence."},
    {"role": "user", "content": "What is a token?"},
    {"role": "assistant", "content": "A token is a small chunk of text the model reads."},
    {"role": "user", "content": "What is a LoRA adapter?"},
]
print("PROMPT ENGINEERING ->", chat(few_shot, 60))

# =========================================================================
# APPROACH 2: RAG (Retrieval Augmented Generation)
# =========================================================================
# STEP 4: A tiny knowledge base (your private/fresh data) ------------------
documents = [
    "Social Eagle AI offers AI automation and chatbot services.",
    "The refund policy allows returns within 14 days of purchase.",
    "Support is available Monday to Friday, 9 AM to 6 PM IST.",
]

# STEP 5: Create embeddings with the SAME SmolLM2 model (no extra model needed)
# Idea: run text through the model, take the last hidden layer and
# average (mean-pool) it over the tokens -> one vector per text.
@torch.no_grad()
def embed(texts):
    vectors = []
    for t in texts:
        enc = tokenizer(t, return_tensors="pt", truncation=True, max_length=256).to(device)
        hidden = model(**enc, output_hidden_states=True).hidden_states[-1]  # (1, seq, dim)
        vectors.append(hidden.mean(dim=1).squeeze(0).float())               # mean pooling
    return F.normalize(torch.stack(vectors), dim=-1)                        # unit length


doc_embeddings = embed(documents)

# STEP 6: Retrieve the most relevant document (cosine similarity) ----------
question = "How many days do I have to return a product?"
q_emb = embed([question])[0]
scores = doc_embeddings @ q_emb
best_doc = documents[int(scores.argmax())]
print("Retrieved context:", best_doc)

# STEP 7: Inject the retrieved text into the prompt ------------------------
rag_messages = [
    {"role": "system", "content": "Answer ONLY using the context provided."},
    {"role": "user", "content": f"Context: {best_doc}\n\nQuestion: {question}"},
]
print("RAG ->", chat(rag_messages, 60))

# =========================================================================
# APPROACH 3: FINE-TUNING  (changes the model weights) -> see files 08-14
# =========================================================================
# STEP 8: Decision table ---------------------------------------------------
print("""
+------------------+---------------------+----------------------+---------------------+
| Approach         | Best for            | Cost / effort        | Updates knowledge?  |
+------------------+---------------------+----------------------+---------------------+
| Prompt eng.      | Quick tests, format | Free, minutes        | No (only context)   |
| RAG              | Fresh/private facts | Vector DB + retrieval| YES, instantly      |
| Fine-tuning      | Style, tone, task   | GPU + dataset needed | Weak for new facts  |
+------------------+---------------------+----------------------+---------------------+
Rule of thumb: Prompt first -> add RAG for facts -> fine-tune for behaviour/style.
They can be combined (fine-tuned model + RAG).
""")
