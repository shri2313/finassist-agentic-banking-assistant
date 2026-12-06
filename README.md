# FinAssist: Agentic Banking Assistant

A banking chatbot built with **LangGraph** and **LangChain**. It answers balance, transaction and loan-EMI questions by calling tools on bank data, so numbers come from code instead of model guesses.

## How it works
```
START -> classify --(banking)--> agent <--> tools --> END
             |
             '--(off-topic)--> reject --> END
```
- **classify**: an LLM guardrail that filters out non-banking questions.
- **agent + tools**: the model picks a tool (`get_balance`, `get_transactions`, `calculate_emi`), the tool runs Python code, and the model answers from the result.
- **Memory**: conversation history is kept per thread with LangGraph's `MemorySaver`.
- **Security**: the customer ID is fixed in code and the tools take no ID argument, so users cannot request another customer's data.

## Tech stack
Python, LangGraph, LangChain, FastAPI, MCP, Gemini / OpenAI (switchable through the `MODEL` setting).

## Run it
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env      # add your API key and MODEL
python agent.py
```
Optional: `uvicorn api:app --reload` (REST API) or `python mcp_server.py` (MCP server).

## Example
```
You: What's my balance?
Bot: Hi Shri! Your current account balance is ₹85,250.75.
You: Tell me a joke
Bot: Sorry, I can only help with banking questions like balance, transactions and EMI.
```
<img width="1082" height="388" alt="image" src="https://github.com/user-attachments/assets/94f27ee4-8710-41be-85fe-c39e4b5d5450" />

## Limitations and next steps
Uses mock data with no real authentication, and memory is lost on restart. Planned: PostgreSQL storage, a RAG node for policy FAQs, and a fraud-check agent.
