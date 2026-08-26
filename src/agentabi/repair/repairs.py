"""Deterministic repair operators for catalog interference.

A repair is an intervention applied **on top of a candidate catalog** that
tries to recover regressions without reverting the evolution itself. v0.1
implements three deterministic operators (mirroring the v0.3 plan):

- ``quarantine``    disable the interfering tool entirely
- ``namespace``     rename it with a discouraging prefix (e.g. ``legacy_``)
- ``description_disambiguation``  steer agents away via its description

Repairs are *proposals*: whether one actually works is decided empirically by
:mod:`agentabi.repair.verify`, which re-runs the regression tasks under the
repaired catalog and also checks for side effects on previously-passing
tasks. Nothing here assumes the repair is correct.

Spec-level semantics: repairs transform the candidate ``MutationSpec``.
For alias tools the repair edits the alias mutation directly; for backend
tools it appends the corresponding in-place mutation.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel

from agentabi.overlay.mutations import MutationSpec, ToolMutation

DEFAULT_STEERING_NOTE = (
    "Prefer the canonical search tool when filtering by a known attribute "
    "such as an email address; this tool does not support that filter."
)


class RepairKind(StrEnum):
    quarantine = "quarantine"
    namespace = "namespace"
    description_disambiguation = "description_disambiguation"
    disclosure = "disclosure"


class RepairSpec(BaseModel):
    kind: RepairKind
    target: str  # tool name as the agent sees it in the candidate catalog
    prefix: str | None = None  # namespace only
    note: str | None = None  # description_disambiguation only
    replace_description: bool = False  # note replaces instead of appending
    label: str = ""

    def display_name(self) -> str:
        return self.label or f"{self.kind.value}:{self.target}"


def _alias_mutations(spec: MutationSpec, target: str) -> list[ToolMutation]:
    return [m for m in spec.mutations if m.kind.value == "alias_addition" and m.name == target]


def apply_repair(candidate_spec: MutationSpec, repair: RepairSpec) -> MutationSpec:
    """Return a new spec implementing `repair` on top of `candidate_spec`.

    For ``disclosure`` the spec is returned unchanged — disclosure is a
    runtime catalog policy (hide the tool from the agent's initial view,
    keep it loadable), applied by the verification harness, not a spec
    transformation.
    """
    if repair.kind is RepairKind.disclosure:
        return candidate_spec.model_copy(
            update={"label": f"{candidate_spec.label}+disclosure:{repair.target}"}
        )
    if repair.kind is RepairKind.quarantine:
        aliases = _alias_mutations(candidate_spec, repair.target)
        if aliases:
            # quarantine an alias == stop exposing it
            fps = {a.fingerprint() for a in aliases}
            mutations = [m for m in candidate_spec.mutations if m.fingerprint() not in fps]
        else:
            mutations = [
                *candidate_spec.mutations,
                ToolMutation(kind="tool_removal", target=repair.target),
            ]
        return MutationSpec(label=f"{candidate_spec.label}+quarantine:{repair.target}", mutations=mutations)

    if repair.kind is RepairKind.namespace:
        prefix = repair.prefix or "legacy_"
        new_name = f"{prefix}{repair.target}"
        mutations: list[ToolMutation] = []
        handled = False
        for m in candidate_spec.mutations:
            if m in _alias_mutations(candidate_spec, repair.target):
                handled = True
                mutations.append(m.model_copy(update={"name": new_name}))
            else:
                mutations.append(m)
        if not handled:
            mutations.append(
                ToolMutation(kind="tool_rename", target=repair.target, name=new_name)
            )
        return MutationSpec(
            label=f"{candidate_spec.label}+namespace:{repair.target}->{new_name}",
            mutations=mutations,
        )

    if repair.kind is RepairKind.description_disambiguation:
        note = repair.note or DEFAULT_STEERING_NOTE
        mutations = []
        handled = False
        for m in candidate_spec.mutations:
            if m in _alias_mutations(candidate_spec, repair.target):
                handled = True
                if repair.replace_description:
                    merged = note
                else:
                    merged = (m.description or "").rstrip()
                    merged = f"{merged} {note}".strip() if merged else note
                mutations.append(m.model_copy(update={"description": merged}))
            else:
                mutations.append(m)
        if not handled:
            # backend tool: we cannot know the current description at spec
            # level, so the caller must supply the full text via `note`.
            if repair.note is None:
                msg = (
                    "description_disambiguation on a backend tool requires an "
                    "explicit note (full replacement description)"
                )
                raise ValueError(msg)
            mutations.append(
                ToolMutation(kind="description_update", target=repair.target, description=note)
            )
        return MutationSpec(
            label=f"{candidate_spec.label}+desc:{repair.target}", mutations=mutations
        )

    msg = f"unknown repair kind: {repair.kind}"  # pragma: no cover
    raise ValueError(msg)


def default_repairs_for(spec: MutationSpec) -> list[RepairSpec]:
    """The standard deterministic repair menu for a candidate's added tools."""
    repairs: list[RepairSpec] = []
    for m in spec.mutations:
        if m.kind.value == "alias_addition" and m.name:
            repairs.append(RepairSpec(kind="quarantine", target=m.name))
            repairs.append(RepairSpec(kind="namespace", target=m.name, prefix="legacy_"))
            repairs.append(RepairSpec(kind="description_disambiguation", target=m.name))
            repairs.append(RepairSpec(kind="disclosure", target=m.name))
    return repairs
