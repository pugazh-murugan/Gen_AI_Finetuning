"""
16 - Building the Model as an API with FastAPI
----------------------------------------------
Serve the merged fine-tuned model over HTTP.

Run server : uvicorn 16_building_model_as_an_api_with_fastapi:app --host 0.0.0.0 --port 8000
             (or)  python 16_building_model_as_an_api_with_fastapi.py
Swagger UI : http://localhost:8000/docs

Test:
  curl -X POST http://localhost:8000/generate -H "Content-Type: application/json" \
       -d '{"question": "What is LoRA?"}'
"""

# STEP 1: Imports ---------------------------------------------------------
from contextlib import asynccontextmanager

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "outputs/merged-model"
SYSTEM_PROMPT = "You are a friendly AI tutor. Answer clearly in 1-2 sentences."
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

# STEP 2: Global holder so the model loads ONCE at startup, not per request ------
state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["tokenizer"] = AutoTokenizer.from_pretrained(MODEL_DIR)
    state["model"] = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=dtype).to(device).eval()
    print("Model loaded on", device)
    yield
    state.clear()                                # cleanup on shutdown


# STEP 3: Create the app --------------------------------------------------------------
app = FastAPI(title="Fine-tuned LLM API", version="1.0", lifespan=lifespan)


# STEP 4: Request / response schemas (validated automatically by Pydantic) ----------------
class GenerateRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    max_new_tokens: int = Field(100, ge=1, le=512)
    temperature: float = Field(0.7, ge=0.0, le=2.0)


class GenerateResponse(BaseModel):
    answer: str


# STEP 5: Health-check endpoint ---------------------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "device": device, "model_loaded": "model" in state}


# STEP 6: Main generation endpoint --------------------------------------------------------------
@app.post("/generate", response_model=GenerateResponse)
def generate(req: GenerateRequest):
    if "model" not in state:
        raise HTTPException(status_code=503, detail="Model not loaded")
    tok, model = state["tokenizer"], state["model"]

    # 6a. Build chat prompt
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": req.question},
    ]
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompt, return_tensors="pt").to(device)

    # 6b. Generate (temperature 0 -> greedy)
    gen_kwargs = {"max_new_tokens": req.max_new_tokens}
    if req.temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=req.temperature, top_p=0.9)
    else:
        gen_kwargs.update(do_sample=False)
    with torch.no_grad():
        out = model.generate(**inputs, **gen_kwargs)

    # 6c. Decode only new tokens and return
    answer = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return GenerateResponse(answer=answer)


# STEP 7: Allow `python 16_...py` to start the server ----------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

# STEP 8: Production notes ---------------------------------------------------------------------------
# - For high throughput use vLLM or TGI instead of plain transformers.
# - Add API-key auth, rate limiting and request logging.
# - Containerise with Docker and run behind nginx / a cloud load balancer.
