"""Cost and latency budget policy for the verifier loop.

A genuine propose, critique, revise pass is several model calls in sequence, and
the critique and revision cannot start until the proposal exists, so it costs
several times what one call costs and its latency does not parallelize.
:class:`BudgetPolicy` is the informational multiplier a caller (or a rate
limiter or cost-accounting layer) reads to decide how much extra spend a
verifier pass on a given kind of output is allowed to consume. The loop reports
the multiplier on the verdict and never throttles or parallelizes anything
itself.

The multipliers are planning figures that you set, not measurements. The
defaults are 3.0 for a high-stakes path (one proposal, one critique, one
revision: at least three calls) and 1.0 for everything else. A real cost depends
on prompt length, model size and how many rounds you run, so replace the
defaults with figures from your own usage.

Pure module: no clock, file, network or environment access.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
import math

__all__ = ["DEFAULT_BUDGET_POLICY", "BudgetPolicy"]


def _positive_finite(name: str, value: float) -> None:
    ok = not isinstance(value, bool) and isinstance(value, (int, float))
    if ok:
        try:
            ok = math.isfinite(value) and value > 0
        except OverflowError:  # an int too large to convert to a float
            ok = False
    if not ok:
        raise ValueError(f"{name} must be a finite number > 0, got {value!r}"[:200])


@dataclass(frozen=True, slots=True)
class BudgetPolicy:
    """Resolves a cost multiplier from a caller-defined path kind.

    A path kind is any string the caller chooses (``"customer_facing"``,
    ``"batch"``, ``"high_stakes"``). The kinds in ``high_stakes_paths`` get
    ``high_stakes_multiplier``; every other kind, including one the caller
    mistyped, gets ``routine_multiplier``, the conservative choice that never
    over-spends on an unrecognized path.
    """

    high_stakes_paths: frozenset[str] = field(default_factory=lambda: frozenset({"high_stakes"}))
    high_stakes_multiplier: float = 3.0
    routine_multiplier: float = 1.0

    def __post_init__(self) -> None:
        paths: Iterable[str] = self.high_stakes_paths
        if isinstance(paths, str):
            # frozenset("high_stakes") would silently become a set of letters.
            raise TypeError("high_stakes_paths must be a collection of strings, not a single string")
        paths = frozenset(paths)
        if not all(isinstance(p, str) for p in paths):
            raise TypeError("high_stakes_paths must contain only strings")
        object.__setattr__(self, "high_stakes_paths", paths)
        _positive_finite("high_stakes_multiplier", self.high_stakes_multiplier)
        _positive_finite("routine_multiplier", self.routine_multiplier)

    def multiplier_for(self, path_kind: str) -> float:
        """Return the budget multiplier for ``path_kind``."""
        return self.high_stakes_multiplier if path_kind in self.high_stakes_paths else self.routine_multiplier

    def is_high_stakes(self, path_kind: str) -> bool:
        return path_kind in self.high_stakes_paths


#: Default policy: kind ``"high_stakes"`` gets 3.0, everything else 1.0.
DEFAULT_BUDGET_POLICY = BudgetPolicy()
