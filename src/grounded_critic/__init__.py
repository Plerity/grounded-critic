"""grounded-critic: a propose, critique, revise verifier with two invariants in code.

1. No ungrounded critique: the critic runs only when a deterministic external
   signal fired. With no signal the draft is accepted with no model call.
2. No same-family judging: before every critic call, the critic's model family
   must verifiably differ from the proposer's, and an unknown family raises.

Standard library only. The package touches no file unless you call
:func:`record_verdict` or :func:`run_shadow`, and uses the network only through
the critic you choose.
"""

from grounded_critic.budget import DEFAULT_BUDGET_POLICY, BudgetPolicy
from grounded_critic.critic import (
    DEFAULT_OLLAMA_URL,
    CallableCritic,
    Critic,
    CriticVerdict,
    OllamaCritic,
    build_prompt,
    parse_critic_response,
)
from grounded_critic.family import (
    KNOWN_FAMILIES,
    FamilyIndependenceError,
    SameFamilyError,
    UnknownFamilyError,
    assert_independent,
    clear_registered_lineage,
    model_family,
    register_lineage,
    resolve_base_model,
)
from grounded_critic.loop import UNGROUNDED_ACCEPT_REASON, VerifierLoop
from grounded_critic.shadow import record_verdict, run_shadow
from grounded_critic.signals import Signal, SignalProvider, StaticSignalProvider, signals_from_checks
from grounded_critic.verdict import DECISIONS, VerifierVerdict

__version__ = "0.1.0"

__all__ = [
    "DECISIONS",
    "DEFAULT_BUDGET_POLICY",
    "DEFAULT_OLLAMA_URL",
    "KNOWN_FAMILIES",
    "UNGROUNDED_ACCEPT_REASON",
    "BudgetPolicy",
    "CallableCritic",
    "Critic",
    "CriticVerdict",
    "FamilyIndependenceError",
    "OllamaCritic",
    "SameFamilyError",
    "Signal",
    "SignalProvider",
    "StaticSignalProvider",
    "UnknownFamilyError",
    "VerifierLoop",
    "VerifierVerdict",
    "__version__",
    "assert_independent",
    "build_prompt",
    "clear_registered_lineage",
    "model_family",
    "parse_critic_response",
    "record_verdict",
    "register_lineage",
    "resolve_base_model",
    "run_shadow",
    "signals_from_checks",
]
