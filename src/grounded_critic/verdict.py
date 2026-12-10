"""The verifier loop's output record.

Pure module: no clock, file, network or environment access. A
:class:`VerifierVerdict` is an immutable snapshot that the caller decides what to
do with. Nothing here writes anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from grounded_critic.signals import Signal

__all__ = ["DECISIONS", "VerifierVerdict"]

#: The only decisions a verdict (or a critic) may carry.
DECISIONS: tuple[str, ...] = ("accept", "revise", "reject")


@dataclass(frozen=True, slots=True)
class VerifierVerdict:
    """The verifier loop's decision for one draft.

    ``decision`` is one of ``"accept"``, ``"revise"`` or ``"reject"``.
    ``grounded`` is ``True`` if and only if at least one external
    :class:`~grounded_critic.signals.Signal` fired and the critic actually ran.
    ``False`` means the loop accepted the draft without invoking any model,
    because nothing grounded a critique. ``critic_model`` is ``None`` in that
    case.
    """

    decision: str
    grounded: bool
    signals: tuple[Signal, ...]
    reasons: tuple[str, ...]
    budget_multiplier: float
    path_kind: str
    proposer_model: str | None = None
    critic_model: str | None = None
    trajectory_summarized: bool = False
    critic_raw_response: str = field(default="", repr=False)

    def __post_init__(self) -> None:
        if self.decision not in DECISIONS:
            raise ValueError(f"VerifierVerdict.decision must be accept/revise/reject, got {self.decision!r}")

    def to_dict(self) -> dict[str, Any]:
        """JSON-serializable form for a recorder or a report.

        ``critic_raw_response`` is omitted when empty: it is the noisiest field
        and carries nothing in the ungrounded-accept case.
        """
        out: dict[str, Any] = {
            "decision": self.decision,
            "grounded": self.grounded,
            "signals": [
                {"source": s.source, "severity": s.severity, "code": s.code, "message": s.message} for s in self.signals
            ],
            "reasons": list(self.reasons),
            "budget_multiplier": self.budget_multiplier,
            "path_kind": self.path_kind,
            "proposer_model": self.proposer_model,
            "critic_model": self.critic_model,
            "trajectory_summarized": self.trajectory_summarized,
        }
        if self.critic_raw_response:
            out["critic_raw_response"] = self.critic_raw_response
        return out
