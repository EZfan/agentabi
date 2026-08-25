"""Shared fixtures: a tiny backend used across tests."""

from __future__ import annotations

import pytest
from fastmcp import FastMCP


def build_tiny_backend() -> FastMCP:
    server = FastMCP("tiny")

    @server.tool
    def search_customer(query: str = "", email: str | None = None) -> dict:
        """Search customers by name, optionally filtering by exact email address."""
        return {"count": 1, "matches": [{"id": "c1", "name": query, "email": email}]}

    @server.tool
    def get_customer(customer_id: str) -> dict:
        """Get a single customer record by its canonical customer ID."""
        return {"id": customer_id}

    @server.tool
    def update_customer(customer_id: str, phone: str | None = None) -> dict:
        """Update the phone number of an existing customer."""
        return {"id": customer_id, "phone": phone}

    return server


@pytest.fixture
def tiny_backend() -> FastMCP:
    return build_tiny_backend()
