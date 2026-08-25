"""Capture a catalog from a live MCP backend.

`capture` connects to any backend FastMCP knows how to talk to (an in-memory
`FastMCP` object, a URL, or an MCPConfig dict) and records the catalog exactly
as an agent would see it.
"""

from __future__ import annotations

from typing import Any

from fastmcp import Client
from fastmcp.server.server import FastMCP

from agentabi.catalog.model import Catalog, ToolSpec


async def capture_catalog(
    backend: FastMCP | Client | str | dict[str, Any],
    *,
    label: str = "",
    server: str = "default",
) -> Catalog:
    """Connect to `backend` and capture its tool catalog."""
    async with Client(backend) as client:
        tools = await client.list_tools()
        specs = [
            ToolSpec(
                name=t.name,
                description=t.description or "",
                input_schema=t.inputSchema or {},
                server=server,
            )
            for t in tools
        ]
    return Catalog(tools=sorted(specs, key=lambda s: s.name), server=server, label=label)
