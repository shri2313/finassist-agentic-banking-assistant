"""REST wrapper around the agent.  Run: uvicorn api:app --reload
Interactive docs are served at http://127.0.0.1:8000/docs"""
from fastapi import FastAPI
from pydantic import BaseModel

from agent import ask

app = FastAPI(title="FinAssist")


class ChatRequest(BaseModel):
    message: str
        thread_id: str = "default"   # one thread_id = one conversation with memory


@app.post("/chat")
def chat(req: ChatRequest):
    return {"reply": ask(req.message, req.thread_id)}
