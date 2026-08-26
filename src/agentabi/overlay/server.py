"""Compile a MutationSpec into a live FastMCP overlay server.

Architecture::

                 Agent
                   │  sees candidate catalog
                   ▼
            AgentABI Overlay        (this module)
         ┌──────────┴──────────┐
         │                     │
   pass-through proxy     alias proxies (renamed,
   + ToolTransforms       param-reduced clones,
                          everything else disabled)
         │                     │
         └──────────┬──────────┘
                    ▼
             original backend   (never modified)

In-place mutations (rename / removal / description / param changes) are applied
through a single ``ToolTransform`` on the pass-through proxy. Each alias gets
its own thin proxy of the same backend exposing exactly one renamed tool — with
every other backend tool disabled on that proxy, so ``search_customer`` and
``lookup_customer`` coexist without leaking duplicates.
"""

from __future__ import annotations

from fastmcp import Client, FastMCP
from fastmcp.server import create_proxy
from fastmcp.server.transforms import ToolTransform
from fastmcp.tools.tool_transform import ArgTransformConfig, ToolTransformConfig

from agentabi.overlay.mutations import MutationSpec, ParamMutation

Backend = FastMCP | str | dict

_IN_PLACE_KINDS = {
    "tool_removal",
    "tool_rename",
    "description_update",
    "param_change",
}


async def backend_tool_names(backend: Backend) -> list[str]:
    """List the backend's tool names (one short-lived MCP session)."""
    async with Client(backend) as client:
        return sorted(t.name for t in await client.list_tools())


def _arg_config(pm: ParamMutation) -> ArgTransformConfig:
    kwargs: dict = {"name": pm.new_name, "description": pm.description}
    if pm.default is not None:
        kwargs["default"] = pm.default
    if pm.kind == "hide":
        kwargs["hide"] = True
    elif pm.kind == "require":
        kwargs["required"] = True
    return ArgTransformConfig(**kwargs)


async def build_overlay(backend: Backend, spec: MutationSpec) -> FastMCP:
    """Build the overlay server exposing `spec` on top of `backend`."""
    overlay = FastMCP(f"agentabi-overlay[{spec.label}]")

    in_place = [m for m in spec.mutations if m.kind.value in _IN_PLACE_KINDS]
    aliases = [m for m in spec.mutations if m.kind.value == "alias_addition"]

    if not in_place:
        overlay.mount(create_proxy(backend))
    else:
        transforms: dict[str, ToolTransformConfig] = {}
        for m in in_place:
            if m.target is None:
                msg = f"mutation {m.kind} requires a target tool"
                raise ValueError(msg)
            cfg = transforms.get(m.target) or ToolTransformConfig()
            if m.kind.value == "tool_removal":
                cfg.enabled = False
            elif m.kind.value == "tool_rename":
                cfg.name = m.name
            if m.description is not None:
                cfg.description = m.description
            for pm in m.params:
                cfg.arguments[pm.param] = _arg_config(pm)
            transforms[m.target] = cfg
        proxy = create_proxy(backend)
        proxy.add_transform(ToolTransform(transforms))
        overlay.mount(proxy)

    if aliases:
        names = await backend_tool_names(backend)
        for m in aliases:
            if m.source is None or m.name is None:
                msg = "alias_addition requires source and name"
                raise ValueError(msg)
            if m.source not in names:
                msg = f"alias source {m.source!r} not found in backend"
                raise ValueError(msg)
            alias_transforms: dict[str, ToolTransformConfig] = {
                m.source: ToolTransformConfig(
                    name=m.name,
                    description=m.description,
                    arguments={pm.param: _arg_config(pm) for pm in m.params},
                )
            }
            for other in names:
                if other != m.source:
                    alias_transforms[other] = ToolTransformConfig(enabled=False)
            alias_proxy = create_proxy(backend)
            alias_proxy.add_transform(ToolTransform(alias_transforms))
            overlay.mount(alias_proxy)

    return overlay


async def overlay_catalog(spec: MutationSpec, backend: Backend):
    """Capture the catalog the overlay exposes (convenience)."""
    from agentabi.catalog.capture import capture_catalog

    return await capture_catalog(await build_overlay(backend, spec), label=spec.label)
