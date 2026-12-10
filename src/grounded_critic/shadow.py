"""Shadow mode: run the loop, record the verdict, change nothing.

Shadow mode lets you watch what the verifier would have decided before you let
it affect anything. The loop runs and its verdict is appended to a file, and
nothing else happens: the draft is not changed, blocked, approved, rejected or
sent. Compare the recorded decisions with what happened to the drafts, then
decide whether to act on them.

:func:`record_verdict` only appends one JSON line to a file whose path you pass
in. There is no default path and no environment variable. :func:`run_shadow`
wraps a loop run and the recording so that **any exception is logged and
swallowed on purpose**: an advisory experiment must never block the caller that
it observes. That includes a same-family refusal and a critic transport error;
in shadow mode they produce no verdict and a log line instead of an exception.
If you want a refusal to be loud, call :meth:`VerifierLoop.run` directly.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
from typing import Any

from grounded_critic.loop import VerifierLoop
from grounded_critic.signals import SignalProvider
from grounded_critic.verdict import VerifierVerdict

__all__ = ["record_verdict", "run_shadow"]

logger = logging.getLogger(__name__)

_RESERVED_KEYS = frozenset({"recorded_at", "record_id", *VerifierVerdict.__dataclass_fields__, "signals"})


def record_verdict(
    verdict: VerifierVerdict,
    *,
    path: str | os.PathLike[str],
    record_id: str | int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Append one JSON line describing ``verdict`` to the file at ``path``.

    Creates the file and its parent directories if they do not exist. The row
    holds ``recorded_at`` (UTC, ISO 8601), ``record_id`` (your identifier for
    the draft, or ``None``), every field of :meth:`VerifierVerdict.to_dict`
    (the decision, ``grounded``, each signal's source, severity, code and
    message, the reasons, the budget multiplier, the path kind, the proposer and
    critic model names, ``trajectory_summarized``, and the critic's raw response
    when there is one), and the keys of ``extra`` at the top level. **The draft
    itself is not recorded**, but signal messages, the critic's reasons and its
    raw response can quote it. A key of ``extra`` that would overwrite one of
    those fields raises ``ValueError``. The row is built and serialized before
    the file is opened, so a value that is not JSON serializable raises
    ``TypeError`` or ``ValueError`` and leaves the file untouched.

    The file is only ever opened for appending, and the file is the only thing
    this function touches. A file it creates gets mode ``0o600`` (owner only,
    minus anything the umask removes) on systems that honour the mode; the
    parent directories it creates get the default mode, and an existing file
    keeps the mode it has. It does not lock the file: several processes
    appending to one path are not coordinated. A genuine I/O failure
    (permissions, full disk) raises; use :func:`run_shadow` when it must not.
    """
    extra_fields = dict(extra) if extra else {}
    clash = sorted(set(extra_fields) & _RESERVED_KEYS)
    if clash:
        raise ValueError(f"extra would overwrite recorded fields: {', '.join(clash)}")
    row: dict[str, Any] = {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "record_id": record_id,
        **verdict.to_dict(),
        **extra_fields,
    }
    line = json.dumps(row, sort_keys=True, allow_nan=False) + "\n"
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    # A new file is created readable by its owner only (0o600, before the umask
    # removes anything more); an existing file keeps the mode it has.
    fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(line)


def run_shadow(
    loop: VerifierLoop,
    draft: str,
    *,
    path_kind: str,
    proposer_model: str,
    signal_provider: SignalProvider,
    log_path: str | os.PathLike[str],
    record_id: str | int | None = None,
    trajectory_summary: str | None = None,
    lineage: Mapping[str, str] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> VerifierVerdict | None:
    """Run ``loop`` over ``draft`` and record the verdict; never raise.

    Returns the verdict when the loop completed (even if writing the record
    then failed), and ``None`` when the loop itself raised. Every ``Exception``
    is caught and logged as a warning that names the stage and the exception
    type only, at every log level: neither the exception message nor a traceback
    is logged, because they can carry URLs or parts of the draft.
    ``BaseException`` that is not an ``Exception`` (``KeyboardInterrupt``,
    ``SystemExit``) is not swallowed.

    This is the one place in the package that swallows errors, deliberately:
    shadow mode observes a pipeline and must not be able to break it.
    """
    try:
        verdict = loop.run(
            draft,
            path_kind=path_kind,
            proposer_model=proposer_model,
            signal_provider=signal_provider,
            trajectory_summary=trajectory_summary,
            lineage=lineage,
        )
    except Exception as exc:
        logger.warning("shadow verifier run failed and was ignored: %s", type(exc).__name__)
        return None
    try:
        record_verdict(verdict, path=log_path, record_id=record_id, extra=extra)
    except Exception as exc:
        logger.warning("shadow verifier record failed and was ignored: %s", type(exc).__name__)
    return verdict
