"""Structural diff between two catalogs.

This is the *shallow* layer of AgentABI: it answers "what changed in the action
space", not "did behavior change". Renames are detected by fingerprint equality
(name changed, description + schema unchanged).
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field

from agentabi.catalog.model import Catalog


class ChangeKind(StrEnum):
    tool_added = "tool_added"
    tool_removed = "tool_removed"
    tool_renamed = "tool_renamed"
    description_changed = "description_changed"
    schema_changed = "schema_changed"


class CatalogChange(BaseModel):
    kind: ChangeKind
    tool: str
    old_name: str | None = None
    new_name: str | None = None
    detail: str = ""


class StructuralChangeSet(BaseModel):
    baseline_label: str = ""
    candidate_label: str = ""
    changes: list[CatalogChange] = Field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not self.changes

    def summary_lines(self) -> list[str]:
        lines: list[str] = []
        for c in self.changes:
            match c.kind:
                case ChangeKind.tool_added:
                    lines.append(f"+ {c.tool}")
                case ChangeKind.tool_removed:
                    lines.append(f"- {c.tool}")
                case ChangeKind.tool_renamed:
                    lines.append(f"~ {c.old_name} -> {c.new_name}")
                case ChangeKind.description_changed:
                    lines.append(f"~ {c.tool}.description")
                case ChangeKind.schema_changed:
                    lines.append(f"~ {c.tool}.inputSchema ({c.detail})")
        return lines


def diff_catalogs(
    baseline: Catalog, candidate: Catalog, *, detect_renames: bool = True
) -> StructuralChangeSet:
    """Compare two catalogs and return the structural change set."""
    base = {t.name: t for t in baseline.tools}
    cand = {t.name: t for t in candidate.tools}

    added = [n for n in cand if n not in base]
    removed = [n for n in base if n not in cand]

    changes: list[CatalogChange] = []
    consumed_added: set[str] = set()

    if detect_renames:
        removed_by_fp: dict[str, str] = {base[n].fingerprint: n for n in removed}
        for n in added:
            src = removed_by_fp.get(cand[n].fingerprint)
            if src is not None:
                changes.append(
                    CatalogChange(
                        kind=ChangeKind.tool_renamed, tool=n, old_name=src, new_name=n
                    )
                )
                consumed_added.add(n)

    for n in added:
        if n not in consumed_added:
            changes.append(CatalogChange(kind=ChangeKind.tool_added, tool=n))

    for n in removed:
        if not (detect_renames and any(c.old_name == n for c in changes)):
            changes.append(CatalogChange(kind=ChangeKind.tool_removed, tool=n))

    for n in base.keys() & cand.keys():
        if base[n].description != cand[n].description:
            changes.append(CatalogChange(kind=ChangeKind.description_changed, tool=n))
        if base[n].input_schema != cand[n].input_schema:
            changed_params = sorted(
                set(base[n].param_names) ^ set(cand[n].param_names)
            )
            shared = set(base[n].param_names) & set(cand[n].param_names)
            for p in shared:
                if base[n].input_schema.get("properties", {}).get(p) != cand[n].input_schema.get(
                    "properties", {}
                ).get(p):
                    changed_params.append(p)
            detail = ",".join(changed_params) if changed_params else "shape"
            changes.append(
                CatalogChange(kind=ChangeKind.schema_changed, tool=n, detail=detail)
            )

    order = {k: i for i, k in enumerate(ChangeKind)}
    changes.sort(key=lambda c: (order[c.kind], c.tool))
    return StructuralChangeSet(
        baseline_label=baseline.label,
        candidate_label=candidate.label,
        changes=changes,
    )


DiffOutcome = Literal["added", "removed", "renamed", "description", "schema", "unchanged"]


def tool_level_diff(
    baseline: Catalog, candidate: Catalog, tool: str
) -> DiffOutcome:  # pragma: no cover - convenience helper
    """Convenience: classify what happened to a single tool name."""
    cs = diff_catalogs(baseline, candidate)
    for c in cs.changes:
        if c.tool == tool or c.old_name == tool or c.new_name == tool:
            return {
                ChangeKind.tool_added: "added",
                ChangeKind.tool_removed: "removed",
                ChangeKind.tool_renamed: "renamed",
                ChangeKind.description_changed: "description",
                ChangeKind.schema_changed: "schema",
            }[c.kind]
    return "unchanged"
