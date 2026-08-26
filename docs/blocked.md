# Blocked items & environment requirements

Work that is scoped and designed but cannot proceed in the current
environment. None of these are conceptual blockers — each has a concrete
unblock condition.

## MCP-Atlas external validity (Track B) — blocked on Docker access

- **Status:** designed (Week-2 plan: reuse their Dockerized server
  environments + 500 public tasks through the AgentABI overlay, not their
  agent harness), not started.
- **Blocker:** the Docker daemon socket requires membership in the `docker`
  group; the current user is not a member and has no passwordless sudo.
- **Unblock:** `sudo usermod -aG docker $USER` followed by a re-login.
- **Then:** `docker pull ghcr.io/scaleapi/mcp-atlas:…`, implement
  `agentabi/benchmark/atlas.py` (environment → backend factory, GTFA claims
  → evaluator), run 50 keyless-server tasks first.

## Microsoft Agent Framework adapter — blocked on packaging

- **Status:** `AgentRunner` protocol is the integration point; the adapter
  is specified (`runtime/maf.py`, mirroring the LangGraph adapter).
- **Blocker:** `microsoft-agents` is not published on the reachable PyPI
  index, and `agent-framework==1.0.0` (what pip resolves here) has an
  internally contradictory dependency tree (`agent-framework-ag-ui` requires
  `agent-framework-core>=1.11`, the package pins `==1.0.0`).
- **Unblock:** use an index carrying current MAF releases, or isolate MAF in
  its own venv and drive AgentABI's harness from it (the protocol boundary
  supports this by design).

## Agent-Diff sandbox (v0.4) — blocked on Docker access

- Same daemon blocker as MCP-Atlas. Requires pulling their self-hosted
  sandbox images; the integration sketch (thin MCP wrapper over their
  deterministic state-diff environments) is in the v0.4 plan.

## Not blocked, deliberately deferred

- **Interference-graph UI beyond the single SVG** — per the v0.2 principle,
  one core diagram is enough until users ask for more.
- **TAU2 benchmark adapter** — third runtime/benchmark family; envelope
  already aggregates any `week1_llm.py`-format results.
