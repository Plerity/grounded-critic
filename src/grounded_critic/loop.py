"""The propose, critique, revise verifier loop.

:class:`VerifierLoop` ties the pieces together and enforces two invariants in
code, not by convention:

1. **No ungrounded critique.** The critic runs only when
   ``signal_provider.collect()`` returns at least one
   :class:`~grounded_critic.signals.Signal`. With no signal the draft is
   accepted without any model call, no family check is made, and the verdict says
   ``grounded=False``. A critique that rests on no external evidence is
   treated as decorative.
2. **No same-family judging.** Before every critic call,
   :func:`~grounded_critic.family.assert_independent` checks that the critic's
   model family verifiably differs from the proposer's. A same-family pairing,
   or a family that cannot be determined, raises before the critic sees the
   draft.

Two more rules shape the loop. For a multi-step output the loop accepts a
``trajectory_summary`` parameter and passes it to the critic as given; it does
not check that the text is a summary or how long it is, so condensing a
trajectory is the caller's job. And a critic that returns a decision outside
``accept``/``revise``/``reject`` is read as ``revise``, never ``accept``. The
``reasons`` of a custom critic are normalized: one string is one reason and
``None`` is none.

The loop performs one piece of I/O, the call to ``critic.critique(...)``,
whatever that critic does. It writes nothing, and it never changes the draft:
what to do with the verdict belongs to the caller. It does not run the "revise"
step itself; the verdict says whether a revision is warranted.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from grounded_critic.budget import DEFAULT_BUDGET_POLICY, BudgetPolicy
from grounded_critic.critic import Critic
from grounded_critic.family import assert_independent
from grounded_critic.signals import Signal, SignalProvider
from grounded_critic.verdict import DECISIONS, VerifierVerdict

__all__ = ["UNGROUNDED_ACCEPT_REASON", "VerifierLoop"]

UNGROUNDED_ACCEPT_REASON = (
    "no external signal fired; a critique with no external evidence is not performed, "
    "so the draft was accepted without invoking the critic"
)


def _reasons_of(value: object) -> tuple[str, ...]:
    """The reasons a custom critic returned, as a tuple of strings.

    A list, tuple or other iterable is read item by item (each item through
    ``str``); a single string (or bytes, or a mapping) is one reason, not one
    per character or key; ``None`` is no reason; any other value is one reason
    through ``str``.
    """
    if value is None:
        return ()
    if isinstance(value, (str, bytes, Mapping)) or not isinstance(value, Iterable):
        return (str(value),)
    return tuple(str(item) for item in value)


@dataclass(frozen=True, slots=True)
class VerifierLoop:
    """Runs one verifier pass over a draft. See the module docstring for the invariants."""

    critic: Critic
    budget: BudgetPolicy = DEFAULT_BUDGET_POLICY

    def run(
        self,
        draft: str,
        *,
        path_kind: str,
        proposer_model: str,
        signal_provider: SignalProvider,
        trajectory_summary: str | None = None,
        lineage: Mapping[str, str] | None = None,
    ) -> VerifierVerdict:
        """Run one verifier pass over ``draft``.

        Args:
            draft: The proposed output (the object of critique).
            path_kind: A caller-defined label for the kind of output; it
                resolves the budget multiplier through ``self.budget`` and is
                copied to the verdict.
            proposer_model: The model name (or a family label such as
                ``"claude-opus"`` for a hosted proposer) that produced
                ``draft``. It is checked against ``self.critic.model`` for
                family independence whenever the critic would run.
            signal_provider: Supplies the external, deterministic signals that
                decide whether the critic runs at all. It is called first and
                exactly once.
            trajectory_summary: For a multi-step output, the text to show the
                critic about how the draft was reached. It is passed on as
                given and is not checked: give a condensed summary, not the
                raw steps. Omit it for a single-shot output.
            lineage: ``{fine-tune tag: base model id}`` for models the family
                table cannot place by name; forwarded to the family check.

        Returns:
            A :class:`~grounded_critic.verdict.VerifierVerdict`.
            ``grounded=False`` means the critic never ran.

        Raises:
            grounded_critic.family.FamilyIndependenceError: the critic is the
                same family as the proposer, or a family cannot be determined.
                Raised before the critic is called.
            ValueError: a model name (or a lineage key or base) is longer than
                512 characters, a lineage loops back on itself or runs over 8
                hops, or two lineage keys read as the same model. Raised before
                the critic is called.
            TypeError: a model name is not a string, ``lineage`` is not a
                mapping, or the signal provider returns something that is not a
                :class:`~grounded_critic.signals.Signal`.
        """
        signals = tuple(signal_provider.collect())
        for signal in signals:
            if not isinstance(signal, Signal):
                raise TypeError(f"signal_provider.collect() must return Signal objects, got {type(signal).__name__}")
        multiplier = self.budget.multiplier_for(path_kind)

        if not signals:
            return VerifierVerdict(
                decision="accept",
                grounded=False,
                signals=(),
                reasons=(UNGROUNDED_ACCEPT_REASON,),
                budget_multiplier=multiplier,
                path_kind=path_kind,
                proposer_model=proposer_model,
                critic_model=None,
                trajectory_summarized=bool(trajectory_summary),
            )

        # Raises on a same-family pairing or an unknown family rather than
        # degrading: a same-family "independent" critique is not independent.
        critic_model = self.critic.model  # read once: the name checked is the name recorded
        assert_independent(proposer_model, critic_model, lineage=lineage)

        critic_verdict = self.critic.critique(draft, [s.summary() for s in signals], trajectory_summary)

        decision = critic_verdict.decision
        reasons = _reasons_of(critic_verdict.reasons)
        if decision not in DECISIONS:
            # A custom critic may return anything; an unknown decision is
            # never read as acceptance.
            reasons += (f"critic returned an unrecognized decision {decision!r}; treated as revise",)
            decision = "revise"

        return VerifierVerdict(
            decision=decision,
            grounded=True,
            signals=signals,
            reasons=reasons,
            budget_multiplier=multiplier,
            path_kind=path_kind,
            proposer_model=proposer_model,
            critic_model=critic_model,
            trajectory_summarized=bool(trajectory_summary),
            critic_raw_response=critic_verdict.raw_response,
        )
