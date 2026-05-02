"""
Mira Backend API — FastAPI
Deploy to Railway.app (free tier)
Keys live HERE on server — never exposed to browser
"""
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
import httpx, os

app = FastAPI(title="Mira AI Backend")

# ── CORS — allow your frontend domain ─────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with your domain when live: ["https://learnwithmira.com"]
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)

# ── API KEYS — set as environment variables on Railway, never hardcode here ────
GROQ_KEY   = os.getenv("GROQ_KEY",   "")   # Set in Railway dashboard
OPENAI_KEY = os.getenv("OPENAI_KEY", "")   # Set in Railway dashboard
FREE_LIMIT = 50

# ── Request schema ─────────────────────────────────────────────────────────────
class Message(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[Message]
    system: str
    plan: Optional[str] = "free"   # "free" or "pro"
    usage_count: Optional[int] = 0

# ── Main chat endpoint ─────────────────────────────────────────────────────────
@app.post("/chat")
async def chat(req: ChatRequest):
    # Check free limit
    if req.plan != "pro" and req.usage_count >= FREE_LIMIT:
        raise HTTPException(429, "Daily free limit reached. Upgrade to Pro!")

    msgs = [{"role": m.role, "content": m.content} for m in req.messages]

    async with httpx.AsyncClient(timeout=35) as client:
        if req.plan == "pro" and OPENAI_KEY:
            # Pro — GPT-4o mini
            r = await client.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {OPENAI_KEY}"},
                json={"model": "gpt-4o-mini", "max_tokens": 1200, "temperature": 0.7,
                      "messages": [{"role": "system", "content": req.system}, *msgs]},
            )
        else:
            # Free — Groq Llama 3.3 70B
            r = await client.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {GROQ_KEY}"},
                json={"model": "llama-3.3-70b-versatile", "max_tokens": 1200, "temperature": 0.7,
                      "messages": [{"role": "system", "content": req.system}, *msgs]},
            )

    if r.status_code != 200:
        raise HTTPException(500, f"AI API error: {r.text[:200]}")

    content = r.json()["choices"][0]["message"]["content"]
    return {"content": content}

@app.get("/")
def health():
    return {"status": "Mira backend running", "groq": bool(GROQ_KEY), "openai": bool(OPENAI_KEY)}
