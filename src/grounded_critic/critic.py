"""The critic step of the propose, critique, revise loop.

A critic is anything with a ``model`` name and a ``critique`` method.
:class:`~grounded_critic.loop.VerifierLoop` checks model-family independence
before it calls :meth:`Critic.critique`; this module holds no independence logic
of its own.

Two critics are provided, both with the standard library only:

* :class:`OllamaCritic` posts to an Ollama server's ``/api/chat`` endpoint with
  ``urllib.request``.
* :class:`CallableCritic` wraps any ``complete(prompt) -> str`` function, so any
  SDK can be plugged in without this package depending on it.

Both build the same prompt (:func:`build_prompt`) and read the answer with the
same rules (:func:`parse_critic_response`). A critic answer the loop cannot
read is never taken as acceptance: invalid JSON, JSON that is not an object, and
an unknown decision all become ``"revise"`` with a reason.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import json
import math
from typing import Any, Protocol
import urllib.parse
import urllib.request

from grounded_critic.verdict import DECISIONS

__all__ = [
    "DEFAULT_OLLAMA_URL",
    "CallableCritic",
    "Critic",
    "CriticVerdict",
    "OllamaCritic",
    "build_prompt",
    "parse_critic_response",
]

#: Where an Ollama server listens by default.
DEFAULT_OLLAMA_URL = "http://localhost:11434"
_DEFAULT_TIMEOUT_S = 120.0
#: Longest ``timeout_s`` accepted (one day); a larger value fails inside ``socket`` at call time.
_MAX_TIMEOUT_S = 86_400.0
#: Longest response body ``OllamaCritic`` reads (4 MiB); a longer one is an error.
_MAX_RESPONSE_BYTES = 4 * 1024 * 1024


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_finite_number(value: object) -> bool:
    try:
        return _is_number(value) and math.isfinite(value)  # type: ignore[arg-type]
    except OverflowError:  # an int too large to convert to a float
        return False

_PROMPT_TEMPLATE = """You are an independent critic reviewing a DRAFT output.
You are NOT the model that wrote this draft: you were chosen specifically \
because a deterministic check flagged a concern, and because you come from a \
different model family than the drafting model (self-critique without an \
external signal is not trustworthy).

EXTERNAL SIGNALS that were deterministically detected on this draft (these \
are NOT your opinion; they come from rule-based checks, not an LLM):
{signals_block}
{trajectory_block}
DRAFT:
---
{draft_text}
---

Decide ONE of:
- "accept": the signals are false alarms or too minor to withhold the draft.
- "revise": the draft has a real, fixable problem and should be edited before \
it is used.
- "reject": the draft should not be used as it is; the underlying signal \
represents a real risk (for example a fabricated claim or a violated \
constraint).

Respond with ONLY a JSON object: {{"decision": "accept"|"revise"|"reject", \
"reasons": ["short reason 1", "short reason 2"]}}. No prose outside the JSON.
"""


@dataclass(frozen=True, slots=True)
class CriticVerdict:
    """The critic's decision, before the loop attaches budget and signal metadata."""

    decision: str
    reasons: tuple[str, ...]
    raw_response: str = ""


class Critic(Protocol):
    """Anything that can critique a grounded draft.

    ``model`` names the critic model; the loop uses it for the family check.
    ``critique`` receives the draft, the one-line summaries of the external
    signals, and optionally the caller's summary text for a multi-step trajectory.
    """

    model: str

    def critique(
        self,
        draft_text: str,
        signal_summaries: list[str],
        trajectory_summary: str | None = None,
    ) -> CriticVerdict: ...


def build_prompt(draft_text: str, signal_summaries: list[str], trajectory_summary: str | None = None) -> str:
    """Render the critic prompt.

    Braces in ``draft_text`` or in a signal message are safe: only the template
    is parsed for placeholders. ``trajectory_summary`` is whatever text the
    caller passes for a multi-step run; it is put in the prompt as given and is
    left out when ``None`` or empty. The library does not check that it is a
    summary or how long it is, so shortening a trajectory is the caller's job.
    The draft is untrusted text placed inside the prompt and can try to instruct
    the critic; this function does not defend against that.
    """
    signals_block = "\n".join(f"- {s}" for s in signal_summaries) or "- (none)"
    trajectory_block = (
        f"\nTRAJECTORY SUMMARY (provided by the caller):\n{trajectory_summary}\n"
        if trajectory_summary
        else ""
    )
    return _PROMPT_TEMPLATE.format(
        signals_block=signals_block,
        trajectory_block=trajectory_block,
        draft_text=draft_text,
    )


def _revise(reason: str, raw: str) -> CriticVerdict:
    return CriticVerdict(decision="revise", reasons=(reason,), raw_response=raw)


def parse_critic_response(content: Any) -> CriticVerdict:
    """Read a critic's answer. Anything unreadable becomes ``"revise"``, never ``"accept"``.

    The answer must be a JSON object with a ``decision`` of ``accept``,
    ``revise`` or ``reject`` (case and surrounding whitespace are ignored).
    ``reasons`` may be a list or a single string; any other type is kept as one
    string. Fenced JSON (a Markdown code block around the object) is not
    unwrapped and counts as invalid JSON.
    """
    raw = content if isinstance(content, str) else repr(content)
    try:
        parsed = json.loads(content)
    except (ValueError, TypeError, RecursionError):
        return _revise("critic response was not valid JSON; defaulting to revise", raw)
    if not isinstance(parsed, dict):
        return _revise("critic response JSON was not an object; defaulting to revise", raw)
    decision = str(parsed.get("decision", "")).strip().lower()
    if decision not in DECISIONS:
        return _revise(f"critic returned an unrecognized decision {decision!r}; defaulting to revise", raw)
    reasons_raw = parsed.get("reasons") or []
    if isinstance(reasons_raw, (list, tuple)):
        reasons = [str(r) for r in reasons_raw]
    else:
        reasons = [str(reasons_raw)]
    return CriticVerdict(decision=decision, reasons=tuple(reasons), raw_response=raw)


class OllamaCritic:
    """:class:`Critic` backed by an Ollama chat model, over HTTP with ``urllib``.

    ``base_url`` must be an ``http`` or ``https`` URL without credentials, a
    query or a fragment (any other scheme, such as ``file``, is refused).

    **What is sent**, as one JSON ``POST`` to ``<base_url>/api/chat`` and to that
    server only: the model name, one ``user`` message holding the whole prompt
    (the instructions, the signal summaries, the draft and, when given, the
    ``trajectory_summary``), ``"stream": false``, ``"format": "json"`` and
    ``options.temperature``. No credential or other field is added.

    **What comes back** is read up to 4 MiB; a longer response raises
    ``ValueError``. A transport failure (connection refused, timeout, an HTTP
    error status) propagates as the ``urllib`` exception; it is not converted to
    a verdict, because no critic ran. A response body that is not JSON, or has no
    message content, is read as an unreadable answer and becomes ``"revise"``.

    ``timeout_s`` is the socket timeout ``urllib`` applies to each blocking
    operation (connecting, sending, each receive). It is **not** a deadline for
    the whole call: a server that keeps sending slowly can take longer, up to
    the size limit.

    ``urllib`` follows redirects. A redirect response from the server is followed
    with a request that carries no body (and a ``307`` or ``308`` is raised as an
    error instead), so the draft is sent only to ``base_url``. ``urllib`` also
    honours the standard ``<scheme>_proxy`` environment variables, which it reads
    when it builds its default opener at the first request in the process.
    """

    def __init__(
        self,
        model: str,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        temperature: float = 0.0,
        timeout_s: float = _DEFAULT_TIMEOUT_S,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not isinstance(base_url, str):
            raise ValueError("base_url must be an http:// or https:// URL")
        parts = urllib.parse.urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.netloc:
            raise ValueError("base_url must be an http:// or https:// URL")
        if "@" in parts.netloc or "?" in base_url or "#" in base_url:
            raise ValueError("base_url must not contain credentials, a query or a fragment")
        if not _is_finite_number(timeout_s) or not 0 < timeout_s <= _MAX_TIMEOUT_S:
            raise ValueError(f"timeout_s must be a number > 0 and <= {_MAX_TIMEOUT_S:g}, got {timeout_s!r}")
        if not _is_finite_number(temperature):
            raise ValueError(f"temperature must be a finite number, got {temperature!r}")
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._temperature = temperature
        self._timeout_s = timeout_s

    def _payload(self, prompt: str) -> dict[str, Any]:
        return {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "format": "json",
            "options": {"temperature": self._temperature},
        }

    def critique(
        self,
        draft_text: str,
        signal_summaries: list[str],
        trajectory_summary: str | None = None,
    ) -> CriticVerdict:
        prompt = build_prompt(draft_text, signal_summaries, trajectory_summary)
        request = urllib.request.Request(
            f"{self._base_url}/api/chat",
            data=json.dumps(self._payload(prompt)).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        # The scheme was checked in __init__, so this cannot open a file: URL.
        with urllib.request.urlopen(request, timeout=self._timeout_s) as response:  # nosec B310
            body = response.read(_MAX_RESPONSE_BYTES + 1)
        if len(body) > _MAX_RESPONSE_BYTES:
            raise ValueError(f"critic server response is larger than {_MAX_RESPONSE_BYTES} bytes")
        try:
            data = json.loads(body)
        except (ValueError, RecursionError):
            return _revise(
                "critic server response was not valid JSON; defaulting to revise",
                body.decode("utf-8", errors="replace"),
            )
        message = data.get("message") if isinstance(data, dict) else None
        content = message.get("content", "") if isinstance(message, dict) else ""
        return parse_critic_response(content if isinstance(content, str) else str(content))


class CallableCritic:
    """:class:`Critic` over any function that takes a prompt and returns the model's text.

    ``complete`` receives the full prompt from :func:`build_prompt` and returns
    the model's raw answer, which is read with :func:`parse_critic_response`.
    ``model`` is the name of the model behind ``complete``; it is what the
    family check sees, so it must name the model that really answers. An
    exception raised by ``complete`` propagates.
    """

    def __init__(self, model: str, complete: Callable[[str], str]) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if not callable(complete):
            raise TypeError("complete must be callable")
        self.model = model
        self._complete = complete

    def critique(
        self,
        draft_text: str,
        signal_summaries: list[str],
        trajectory_summary: str | None = None,
    ) -> CriticVerdict:
        prompt = build_prompt(draft_text, signal_summaries, trajectory_summary)
        return parse_critic_response(self._complete(prompt))
