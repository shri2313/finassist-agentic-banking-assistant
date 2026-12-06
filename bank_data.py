"""
Mock banking data layer.

Deliberately kept free of any LLM code: the same functions are used by the
LangGraph agent (agent.py) and the MCP server (mcp_server.py), and they can be
unit-tested on their own. SQLite/PostgreSQL can replace these dictionaries
later without touching the agent.
"""

ACCOUNTS = {
    "C001": {"name": "Shri", "balance": 85250.75},
}

TRANSACTIONS = {
    "C001": [
        {"date": "2026-12-05", "description": "Restaurant",       "amount": -1200.00},
        {"date": "2026-12-04", "description": "Electricity bill", "amount": -1850.50},
        {"date": "2026-12-03", "description": "Amazon purchase",  "amount": -2499.00},
        {"date": "2026-12-01", "description": "Salary credit",    "amount": 75000.00},
    ],
}


def get_balance(customer_id: str) -> dict:
    return ACCOUNTS.get(customer_id, {"error": "Customer not found"})


def get_transactions(customer_id: str, count: int = 3) -> list:
    return TRANSACTIONS.get(customer_id, [])[:count]


def calculate_emi(principal: float, annual_rate: float, months: int) -> dict:
    """Standard EMI formula: P*r*(1+r)^n / ((1+r)^n - 1), r = monthly rate."""
    r = annual_rate / 12 / 100
    emi = principal * r * (1 + r) ** months / ((1 + r) ** months - 1)
    return {"monthly_emi": round(emi, 2), "total_interest": round(emi * months - principal, 2)}
