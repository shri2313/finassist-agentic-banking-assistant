"""REST API + web UI for FinAssist.  Run: uvicorn api:app --reload
Open http://127.0.0.1:8000  (UI)  or  /docs  (interactive API docs)

Two kinds of endpoints:
- /balance, /transactions, /emi: direct data fetch for the UI buttons. No LLM is
  involved, so results are instant, exact and cannot be affected by prompt injection.
- /chat: free-text questions go through the LangGraph agent, where the guardrail
  and safety prompts live (always server-side, never in the browser).
"""
from pathlib import Path

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import bank_data
from agent import CUSTOMER_ID, ask

app = FastAPI(title="FinAssist")


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    thread_id: str = Field(default="default", max_length=64)


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/chat")
def chat(req: ChatRequest):
    return {"reply": ask(req.message, req.thread_id)}


@app.get("/balance")
def balance():
    return bank_data.get_balance(CUSTOMER_ID)


@app.get("/transactions")
def transactions(count: int = Query(3, ge=1, le=10)):
    return bank_data.get_transactions(CUSTOMER_ID, count)


@app.get("/emi")
def emi(
    principal: float = Query(gt=0, le=100_000_000),
    annual_rate: float = Query(gt=0, le=50),
    months: int = Query(gt=0, le=360),
):
    return bank_data.calculate_emi(principal, annual_rate, months)