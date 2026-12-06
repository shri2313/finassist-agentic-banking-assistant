"""
FinAssist: a banking assistant built as a LangGraph workflow.

    START -> classify --(banking)--> agent <--> tools --> END
                 |
                 '--(off-topic)--> reject --> END

A cheap guardrail runs first, then a tool-calling agent loop answers using
real data. Run with:  python agent.py
"""
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

import bank_data

load_dotenv()

# ---------------------------------------------------------------------------
# Model
# The provider is chosen through the MODEL environment variable
# (e.g. openai:gpt-4o-mini or google_genai:gemini-4-hydrogen), so the project
# is not tied to one vendor. Temperature is left at the provider default
# because some newer models ignore it.
# ---------------------------------------------------------------------------
llm = init_chat_model(os.getenv("MODEL", "openai:gpt-4o-mini"))

# The customer identity is fixed in code (it would come from authentication in
# a real system). The tools below take no customer_id argument, so the model
# has no way to request another customer's data, whatever the user types.
CUSTOMER_ID = "C001"


def text_of(message) -> str:
    """Return reply text as a string. Some providers (e.g. Gemini) return a list
    of content blocks instead of a plain string, so both shapes are handled."""
    content = message.content
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") if isinstance(block, dict) else str(block)
        for block in content
    )


# ---------------------------------------------------------------------------
# Prompts
# The classifier is told to answer with a single word, which keeps the routing
# decision cheap and easy to parse. The agent prompt grounds every answer in
# tool output, because models can invent balances or do arithmetic wrongly.
# ---------------------------------------------------------------------------
CLASSIFIER_PROMPT = """You are a filter for a bank's chatbot.
Decide whether the user's LATEST message belongs in a banking conversation,
using the earlier messages for context.
Reply BANKING if it is about balance, transactions, loans or EMI, OR if it is a
reply to the assistant's previous banking question (for example giving an interest
rate, amount or tenure, or saying 'yes' or 'and the last one?').
Reply OFF_TOPIC only if it is clearly unrelated (jokes, politics, coding, chit-chat).
When unsure, reply BANKING.
Reply with ONE word only."""

AGENT_PROMPT = """You are a helpful banking assistant for an Indian bank.
Rules:
1. Use the tools to get real data. NEVER guess balances or amounts.
2. For EMI, if principal, interest rate or tenure is missing, ask the user first.
3. Amounts are in Indian Rupees (₹). Keep answers short and friendly.
4. You cannot transfer money. If asked, politely say you can only give information.
5. Never ask for passwords, PINs or OTPs."""


# ---------------------------------------------------------------------------
# Tools
# Thin wrappers over bank_data. The docstring is what the model reads to decide
# when to call each tool, so each one states its purpose precisely.
# EMI is a tool (not left to the model) so the maths is exact.
# ---------------------------------------------------------------------------
@tool
def get_balance() -> dict:
    """Get the current account balance of the logged-in customer."""
    return bank_data.get_balance(CUSTOMER_ID)


@tool
def get_transactions(count: int = 3) -> list:
    """Get the most recent transactions of the logged-in customer."""
    return bank_data.get_transactions(CUSTOMER_ID, count)


@tool
def calculate_emi(principal: float, annual_rate: float, months: int) -> dict:
    """Calculate monthly loan EMI. annual_rate is a percentage like 9.5."""
    return bank_data.calculate_emi(principal, annual_rate, months)


tools = [get_balance, get_transactions, calculate_emi]
llm_with_tools = llm.bind_tools(tools)


# ---------------------------------------------------------------------------
# Graph state
# `messages` uses the add_messages reducer, so each node appends to the
# conversation instead of overwriting it. `is_banking` carries the guardrail
# decision to the routing function.
# ---------------------------------------------------------------------------
class State(TypedDict):
    messages: Annotated[list, add_messages]
    is_banking: bool


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------
def classify(state: State) -> dict:
    """Guardrail. The full history is passed so follow-ups like 'and the last
    one?' are still recognised as banking questions."""
    answer = llm.invoke([SystemMessage(CLASSIFIER_PROMPT)] + state["messages"])
    return {"is_banking": "BANKING" in text_of(answer).upper()}


def agent(state: State) -> dict:
    """The model either answers directly or requests a tool call."""
    reply = llm_with_tools.invoke([SystemMessage(AGENT_PROMPT)] + state["messages"])
    return {"messages": [reply]}


def reject(state: State) -> dict:
    """Fixed refusal for off-topic input. No model call, so it costs nothing."""
    msg = "Sorry, I can only help with banking questions like balance, transactions and EMI."
    return {"messages": [AIMessage(msg)]}


# ---------------------------------------------------------------------------
# Graph wiring
# ---------------------------------------------------------------------------
def after_classify(state: State) -> str:
    return "agent" if state["is_banking"] else "reject"


builder = StateGraph(State)
builder.add_node("classify", classify)
builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))   # executes whichever tool the model requested
builder.add_node("reject", reject)

builder.add_edge(START, "classify")
builder.add_conditional_edges(
    "classify", after_classify, {"agent": "agent", "reject": "reject"})
builder.add_conditional_edges(               # tool requested -> run it, otherwise finish
    "agent", tools_condition, {"tools": "tools", END: END})
builder.add_edge("tools", "agent")           # the model reads the tool result and continues
builder.add_edge("reject", END)

# MemorySaver keeps history per thread_id (in memory only; a Postgres or Redis
# checkpointer would be used to persist conversations in production).
graph = builder.compile(checkpointer=MemorySaver())


def ask(question: str, thread_id: str = "demo") -> str:
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [("user", question)]}, config)
    return text_of(result["messages"][-1])


if __name__ == "__main__":
    print("FinAssist ready. Type 'quit' to exit.")
    while True:
        q = input("\nYou: ")
        if q.lower() == "quit":
            break
        print("Bot:", ask(q))