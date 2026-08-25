"""Catalog model, fingerprinting, capture, and structural diff."""

from __future__ import annotations

from fastmcp import Client

from agentabi.catalog.capture import capture_catalog
from agentabi.catalog.diff import ChangeKind, diff_catalogs
from agentabi.catalog.fingerprint import fingerprint_json
from agentabi.catalog.model import Catalog, ToolSpec
from conftest import build_tiny_backend


def _catalog(tools: list[ToolSpec], label: str = "") -> Catalog:
    return Catalog(tools=tools, label=label)


def _spec(name: str, description: str = "d", schema: dict | None = None) -> ToolSpec:
    return ToolSpec(name=name, description=description, input_schema=schema or {"type": "object"})


def test_fingerprint_is_order_insensitive():
    a = fingerprint_json({"x": 1, "y": [1, 2]})
    b = fingerprint_json({"y": [1, 2], "x": 1})
    assert a == b


def test_tool_fingerprint_ignores_name_but_covers_description_and_schema():
    t1 = _spec("a", "desc", {"type": "object", "properties": {"p": {}}})
    t2 = _spec("b", "desc", {"properties": {"p": {}}, "type": "object"})
    t3 = _spec("a", "other", {"type": "object", "properties": {"p": {}}})
    t4 = _spec("a", "desc", {"type": "object", "properties": {"q": {}}})
    assert t1.fingerprint == t2.fingerprint  # same content, different name
    assert t1.fingerprint != t3.fingerprint  # description matters
    assert t1.fingerprint != t4.fingerprint  # schema matters


async def test_capture_catalog_records_tools():
    catalog = await capture_catalog(build_tiny_backend(), label="tiny")
    assert catalog.label == "tiny"
    assert set(catalog.tool_names()) == {"search_customer", "get_customer", "update_customer"}
    search = catalog.tool("search_customer")
    assert search is not None
    assert "email" in search.param_names


def test_diff_detects_addition_and_removal():
    base = _catalog([_spec("a", "keep"), _spec("b", "tool b")])
    cand = _catalog([_spec("a", "keep"), _spec("c", "tool c")])
    changes = diff_catalogs(base, cand)
    kinds = {(c.kind, c.tool) for c in changes.changes}
    assert (ChangeKind.tool_removed, "b") in kinds
    assert (ChangeKind.tool_added, "c") in kinds


def test_diff_detects_rename_via_fingerprint():
    base = _catalog([_spec("search", "find things")])
    t = _spec("lookup", "find things")
    cand = _catalog([t])
    changes = diff_catalogs(base, cand)
    assert changes.changes and changes.changes[0].kind == ChangeKind.tool_renamed
    assert changes.changes[0].old_name == "search"
    assert changes.changes[0].new_name == "lookup"


def test_diff_detects_description_and_schema_changes():
    base = _catalog([_spec("a", "old desc", {"properties": {"p": {"type": "string"}}})])
    cand = _catalog([_spec("a", "new desc", {"properties": {"q": {"type": "string"}}})])
    changes = diff_catalogs(base, cand)
    kinds = {c.kind for c in changes.changes}
    assert ChangeKind.description_changed in kinds
    assert ChangeKind.schema_changed in kinds
    schema_change = next(c for c in changes.changes if c.kind == ChangeKind.schema_changed)
    assert set(schema_change.detail.split(",")) == {"p", "q"}


def test_diff_empty_when_identical():
    base = _catalog([_spec("a", "d")])
    cand = _catalog([_spec("a", "d")])
    assert diff_catalogs(base, cand).is_empty


async def test_capture_is_stable_across_connections():
    b = build_tiny_backend()
    c1 = await capture_catalog(b)
    async with Client(b):
        pass
    c2 = await capture_catalog(b)
    assert c1.fingerprint == c2.fingerprint
