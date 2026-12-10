"""External-signal grounding primitives.

A :class:`Signal` is one piece of external, deterministic evidence that a draft
has a problem: a validator that failed, a test result, a retrieval or grounding
check that found no support. It is never a language-model opinion, because a
critique that rests on nothing but another model's opinion adds no evidence.

:class:`SignalProvider` is the seam :class:`~grounded_critic.loop.VerifierLoop`
uses to decide whether the critic may run at all. A provider that returns an
empty list means "nothing grounded a critique of this draft", and the loop then
accepts the draft without calling any model.

Pure module: no clock, file, network or environment access. The caller runs its
own deterministic checks and hands the results over, either through
:class:`StaticSignalProvider` or through its own :class:`SignalProvider`.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "Signal",
    "SignalProvider",
    "StaticSignalProvider",
    "signals_from_checks",
]

_SEVERITIES = frozenset({"block", "warn"})


@dataclass(frozen=True, slots=True)
class Signal:
    """One piece of external, deterministic evidence grounding a critique.

    ``source`` names the deterministic check that produced it (for example
    ``"json_schema"`` or ``"unit_tests"``). ``severity`` is ``"block"`` (a hard
    check failed) or ``"warn"`` (advisory). A signal never carries a model's
    opinion: that would defeat the reason the loop gates the critic on signals.
    """

    source: str
    severity: str
    code: str
    message: str

    def __post_init__(self) -> None:
        if self.severity not in _SEVERITIES:
            raise ValueError(f"Signal.severity must be 'block' or 'warn', got {self.severity!r}")

    def summary(self) -> str:
        """One-line human-readable form, used in the critic prompt and in logs."""
        return f"[{self.severity}/{self.source}] {self.code}: {self.message}"


@runtime_checkable
class SignalProvider(Protocol):
    """Anything that can produce a (possibly empty) list of external signals."""

    def collect(self) -> list[Signal]: ...


@dataclass(frozen=True, slots=True)
class StaticSignalProvider:
    """A :class:`SignalProvider` over an already-collected, fixed set of signals.

    The common case: the caller ran its deterministic checks before invoking the
    loop and only has to pass the result through the same seam every other
    provider uses. ``collect`` returns a new list on every call, so a caller
    that mutates the result cannot change the provider.
    """

    signals: tuple[Signal, ...]

    def __post_init__(self) -> None:
        # Accept any iterable of Signal (a list is the usual slip) but store a tuple.
        object.__setattr__(self, "signals", tuple(self.signals))

    def collect(self) -> list[Signal]:
        return list(self.signals)


def _entries(checks: Mapping[str, Any], key: str) -> Iterable[Any]:
    value = checks.get(key)
    if value is None:
        return ()
    if isinstance(value, (list, tuple)):
        return value
    # A bare string would otherwise be iterated one character at a time and
    # produce one signal per letter.
    raise TypeError(f"checks[{key!r}] must be a list or tuple, got {type(value).__name__}")


def _entry_parts(entry: Any, default_code: str) -> tuple[str, str]:
    if isinstance(entry, Mapping):
        return str(entry.get("code", default_code)), str(entry.get("message", ""))
    return default_code, str(entry)


def signals_from_checks(checks: Mapping[str, Any], source: str) -> list[Signal]:
    """Convert ``{"blocking": [...], "warnings": [...]}`` into a list of signals.

    Each ``blocking`` entry becomes a ``severity="block"`` signal and each
    ``warnings`` entry a ``severity="warn"`` signal. An entry is either a mapping
    with optional ``code`` and ``message`` keys, or a plain string, which becomes
    the message (with the code ``"blocking"`` or ``"warn"``). Other keys, such as
    a ``passed`` flag, are ignored: the lists are the evidence. An all-clear
    result, with empty or missing lists, yields an empty list, which is exactly
    the "no external signal fired" case in which the loop skips the critic.

    Raises ``TypeError`` when ``checks`` is not a mapping or a list key holds
    something other than a list or tuple.
    """
    if not isinstance(checks, Mapping):
        raise TypeError(f"checks must be a mapping, got {type(checks).__name__}")
    signals: list[Signal] = []
    for entry in _entries(checks, "blocking"):
        code, message = _entry_parts(entry, "blocking")
        signals.append(Signal(source=source, severity="block", code=code, message=message))
    for entry in _entries(checks, "warnings"):
        code, message = _entry_parts(entry, "warn")
        signals.append(Signal(source=source, severity="warn", code=code, message=message))
    return signals
