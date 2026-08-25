"""AgentABI — behavioral compatibility testing for evolving agent toolchains.

AgentABI answers a question schema checkers cannot: *does this toolchain
change break agent behavior, which change caused it, and does reverting that
change recover the lost behavior?*

It is a thin control plane on top of existing infrastructure:

- FastMCP provides the MCP proxy and tool transforms (the *evolution overlay*)
- the experiment protocol (paired execution, regression extraction,
  counterfactual attribution, delta debugging) is the actual novelty here

Quick tour::

    from agentabi.fixtures.crm import alias_candidate, crm_harness
    from agentabi.experiment.model import Condition
    from agentabi.overlay.mutations import MutationSpec

    harness = crm_harness()
    baseline = await harness.run_spec(MutationSpec(label="baseline"),
                                      condition=Condition.baseline)
    candidate = await harness.run_spec(alias_candidate(),
                                       condition=Condition.candidate)
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
