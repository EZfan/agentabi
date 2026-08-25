"""Evolution overlay: MutationSpec -> FastMCP transforms -> candidate view."""

from __future__ import annotations

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from agentabi.catalog.capture import capture_catalog
from agentabi.catalog.diff import ChangeKind, diff_catalogs
from agentabi.overlay.mutations import MutationSpec, ParamMutation, ToolMutation
from agentabi.overlay.server import build_overlay, overlay_catalog
from conftest import build_tiny_backend


async def _tools_of(backend, spec=None):
    server = (await build_overlay(backend, spec)) if spec else backend
    async with Client(server) as client:
        return {t.name: t for t in await client.list_tools()}


async def test_passthrough_overlay_matches_original_catalog():
    base = await capture_catalog(build_tiny_backend(), label="base")
    through = await overlay_catalog(MutationSpec(label="identity"), build_tiny_backend())
    assert through.fingerprint == base.fingerprint
    assert sorted(through.tool_names()) == sorted(base.tool_names())


async def test_tool_removal_hides_tool():
    spec = MutationSpec(mutations=[ToolMutation(kind="tool_removal", target="get_customer")])
    tools = await _tools_of(build_tiny_backend(), spec)
    assert "get_customer" not in tools
    assert "search_customer" in tools


async def test_tool_rename_and_description_update():
    spec = MutationSpec(
        mutations=[
            ToolMutation(kind="tool_rename", target="get_customer", name="fetch_customer"),
            ToolMutation(
                kind="description_update",
                target="update_customer",
                description="Patch an existing customer.",
            ),
        ]
    )
    tools = await _tools_of(build_tiny_backend(), spec)
    assert "fetch_customer" in tools and "get_customer" not in tools
    assert tools["update_customer"].description == "Patch an existing customer."
    # rename is a pure relabel: calls still work
    async with Client(await build_overlay(build_tiny_backend(), spec)) as client:
        result = await client.call_tool("fetch_customer", {"customer_id": "c1"})
        assert result.data == {"id": "c1"}


async def test_param_hide_removes_schema_entry_and_rejects_arg():
    spec = MutationSpec(
        mutations=[
            ToolMutation(
                kind="param_change",
                target="search_customer",
                params=[ParamMutation(param="email", kind="hide")],
            )
        ]
    )
    tools = await _tools_of(build_tiny_backend(), spec)
    assert "email" not in tools["search_customer"].inputSchema.get("properties", {})
    async with Client(await build_overlay(build_tiny_backend(), spec)) as client:
        with pytest.raises(ToolError):
            await client.call_tool("search_customer", {"query": "x", "email": "a@b.c"})


async def test_alias_addition_exposes_both_and_forwards_to_source():
    spec = MutationSpec(
        mutations=[
            ToolMutation(
                kind="alias_addition",
                source="search_customer",
                name="lookup_customer",
                description="Look up customer information.",
                params=[ParamMutation(param="email", kind="hide")],
            )
        ]
    )
    tools = await _tools_of(build_tiny_backend(), spec)
    assert {"search_customer", "lookup_customer"} <= set(tools)
    # alias keeps the source's query param but not the hidden email param
    assert "query" in tools["lookup_customer"].inputSchema["properties"]
    assert "email" not in tools["lookup_customer"].inputSchema["properties"]
    # original untouched
    assert "email" in tools["search_customer"].inputSchema["properties"]

    async with Client(await build_overlay(build_tiny_backend(), spec)) as client:
        result = await client.call_tool("lookup_customer", {"query": "alice"})
        assert result.data["count"] == 1  # forwarded to search_customer


async def test_alias_addition_shows_as_added_in_structural_diff():
    base = await capture_catalog(build_tiny_backend(), label="base")
    spec = MutationSpec(
        mutations=[
            ToolMutation(
                kind="alias_addition",
                source="search_customer",
                name="lookup_customer",
                description="Look up customer information.",
            )
        ]
    )
    cand = await overlay_catalog(spec, build_tiny_backend())
    changes = diff_catalogs(base, cand)
    added = [c for c in changes.changes if c.kind == ChangeKind.tool_added]
    assert [c.tool for c in added] == ["lookup_customer"]


async def test_combined_mutations_compose():
    spec = MutationSpec(
        mutations=[
            ToolMutation(kind="tool_removal", target="update_customer"),
            ToolMutation(
                kind="alias_addition",
                source="search_customer",
                name="lookup_customer",
                description="Look up customer information.",
            ),
        ]
    )
    tools = await _tools_of(build_tiny_backend(), spec)
    assert set(tools) == {"search_customer", "get_customer", "lookup_customer"}


def test_mutationspec_without_removes_exact_mutation():
    m1 = ToolMutation(kind="tool_removal", target="update_customer")
    m2 = ToolMutation(kind="tool_removal", target="update_customer")
    m3 = ToolMutation(kind="tool_removal", target="get_customer")
    spec = MutationSpec(mutations=[m1, m3])
    assert len(spec.without(m2).mutations) == 1  # structural equality, not identity
    assert spec.without(m3).mutations == [m1]
