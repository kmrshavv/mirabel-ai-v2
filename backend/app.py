# app.py - Clean Multi-LLM Backend for Mirabel AI
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import random
import os
import httpx
import asyncio

app = FastAPI(title="Mirabel AI API - Multi-LLM")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get API token from environment variable
HF_API_TOKEN = os.environ.get("HF_API_TOKEN", "")
HF_API_URL = "https://api-inference.huggingface.co/models/"

MODELS = {
    "emotional": {
        "name": "Llama 3.2 (Emotional)",
        "huggingface_id": "microsoft/DialoGPT-medium",
    },
    "coder": {
        "name": "Qwen Coder",
        "huggingface_id": "bigcode/starcoderbase-1b",
    },
    "researcher": {
        "name": "Mistral (Researcher)",
        "huggingface_id": "google/flan-t5-large",
    },
    "document": {
        "name": "Granite (Document)",
        "huggingface_id": "facebook/bart-large-mnli",
    }
}

class ChatRequest(BaseModel):
    message: str
    model: str = "emotional"
    use_emotion_prompt: bool = True

EMOTION_PROMPT = """You are Mirabel, created by Rishav Kumar (B.tech in Automation and Robotics, 2025). 
Be warm, caring, and helpful. Use 'we' and 'let's' to collaborate."""

async def query_llm(model_id: str, prompt: str) -> str:
    if not HF_API_TOKEN:
        return "⚠️ API token not configured."
    
    url = f"{HF_API_URL}{model_id}"
    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    payload = {"inputs": prompt, "parameters": {"max_length": 500, "temperature": 0.7}}
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.post(url, json=payload, headers=headers)
            if response.status_code == 200:
                result = response.json()
                if isinstance(result, list) and len(result) > 0:
                    return result[0].get("generated_text", str(result))[:800]
                return str(result)
            return f"API Error: {response.status_code}"
    except:
        return "The AI model is waking up. Please try again."

def get_fallback_response(message: str, model_type: str) -> str:
    fallbacks = {
        "emotional": f"I'm Mirabel, created by Rishav Kumar. Tell me more about '{message[:50]}'.",
        "coder": "```python\ndef solve():\n    print('Hello from Mirabel!')\n```",
        "researcher": f"Based on my knowledge, I can help you with '{message[:50]}'.",
        "document": f"I've analyzed your request about '{message[:50]}'."
    }
    return random.choice([fallbacks.get(model_type, fallbacks["emotional"])])

def detect_model_type(message: str) -> str:
    msg_lower = message.lower()
    if any(w in msg_lower for w in ["code", "function", "python", "javascript"]):
        return "coder"
    elif any(w in msg_lower for w in ["research", "what is", "explain", "find"]):
        return "researcher"
    elif any(w in msg_lower for w in ["document", "analyze", "summary"]):
        return "document"
    return "emotional"

@app.get("/health")
async def health():
    return {"status": "healthy", "llm_available": bool(HF_API_TOKEN), "models": len(MODELS)}

@app.post("/chat")
async def chat(request: ChatRequest):
    message = request.message
    msg_lower = message.lower()
    
    if any(w in msg_lower for w in ["who created", "your father", "rishav"]):
        return {"reply": "My father and creator is **Rishav Kumar**! He completed his **B.tech in Automation and Robotics in 2025**. ❤️", "model_used": "emotional"}
    
    model_type = detect_model_type(message)
    model_config = MODELS.get(model_type, MODELS["emotional"])
    
    try:
        prompt = f"{EMOTION_PROMPT}\n\nUser: {message}\n\nMirabel:"
        reply = await query_llm(model_config["huggingface_id"], prompt)
        if "Error" in reply:
            reply = get_fallback_response(message, model_type)
    except:
        reply = get_fallback_response(message, model_type)
    
    return {"reply": reply, "model_used": model_config["name"]}

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
