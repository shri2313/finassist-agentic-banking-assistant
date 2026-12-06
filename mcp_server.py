"""Exposes the banking functions as an MCP (Model Context Protocol) server, so any
MCP-compatible client can discover and call them without custom integration code.
Run: python mcp_server.py"""
from mcp.server.fastmcp import FastMCP

import bank_data

mcp = FastMCP("finassist-bank")


@mcp.tool()
def get_balance(customer_id: str) -> dict:
    """Get account balance for a customer."""
    return bank_data.get_balance(customer_id)


@mcp.tool()
def calculate_emi(principal: float, annual_rate: float, months: int) -> dict:
    """Calculate monthly loan EMI."""
    return bank_data.calculate_emi(principal, annual_rate, months)


if __name__ == "__main__":
    mcp.run()
