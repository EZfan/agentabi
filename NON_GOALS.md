# Non-Goals

AgentABI is deliberately narrow. To keep the positioning sharp (and the
codebase small), it will **not** become any of the following:

- ❌ **Another agent framework** — AgentABI runs *on top of* runtimes
  (Microsoft Agent Framework, generic OpenAI-compatible loops, …), it does
  not compete with them.
- ❌ **Another MCP proxy / gateway** — FastMCP is the substrate; the overlay
  is a compile target for `MutationSpec`s, not a production gateway.
- ❌ **An observability / trace-viewer platform** — traces are recorded
  because attribution needs them, not to build dashboards.
- ❌ **Generic LLM evaluation** — only paired, catalog-controlled behavioral
  comparison. No leaderboards, no aggregate quality scores.
- ❌ **Prompt regression testing** — the system under test is the *toolchain
  action space*, held-to-constant prompts and models.
- ❌ **An MCP schema checker / contract tester** — structural diff is an
  input to the protocol, and mcp-contracts already does that job well.
- ❌ **An MCP security scanner** — no.
- ❌ **Agent trace alignment / semantic diff** — AgentDelta occupies that
  space; AgentABI consumes first-divergence information only.
- ❌ **A benchmark leaderboard** — fixtures and adapters, no rankings.
- ❌ **Model training / RL / fine-tuning** — repairs are verified
  interventions on the catalog, not learned policies.

If a feature request expands scope past behavioral compatibility of agent
toolchains, it belongs in another project.
