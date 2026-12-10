"""Grounded versus ungrounded critique, and a same-family refusal.

Run from the repository root with:

    PYTHONPATH=src python examples/basic.py

No network and no model is used. The proposer is a made-up model name and the
critic is a CallableCritic that returns canned JSON, so the example shows the
loop's behaviour, not any real model's.
"""

from __future__ import annotations

import json

from grounded_critic import (
    CallableCritic,
    FamilyIndependenceError,
    Signal,
    SignalProvider,
    StaticSignalProvider,
    VerifierLoop,
    VerifierVerdict,
)

SCHEMA = {"name": str, "email": str, "age": int}


def check_against_schema(draft: str) -> list[Signal]:
    """A deterministic check, in the shape of a JSON-schema validator."""
    try:
        data = json.loads(draft)
    except ValueError:
        return [Signal("schema", "block", "not_json", "draft is not valid JSON")]
    signals = []
    for key, expected in SCHEMA.items():
        if key not in data:
            signals.append(Signal("schema", "block", "missing_key", f"required key {key!r} is missing"))
        elif not isinstance(data[key], expected):
            signals.append(Signal("schema", "block", "wrong_type", f"{key!r} should be {expected.__name__}"))
    return signals


def canned_critic_answer(prompt: str) -> str:
    """Stands in for a real model: always answers the same JSON."""
    return '{"decision": "revise", "reasons": ["age is a string; the schema wants an integer"]}'


def show(label: str, verdict: VerifierVerdict) -> None:
    print(f"{label}: decision={verdict.decision} grounded={verdict.grounded} critic_model={verdict.critic_model}")


def main() -> dict[str, object]:
    critic = CallableCritic("gemma3:27b", canned_critic_answer)
    loop = VerifierLoop(critic=critic)
    results: dict[str, object] = {}

    # 1. The check fails, so a signal fires and the critic is allowed to run.
    bad_draft = '{"name": "Ada Example", "email": "ada@example.com", "age": "thirty"}'
    provider: SignalProvider = StaticSignalProvider(tuple(check_against_schema(bad_draft)))
    grounded = loop.run(bad_draft, path_kind="high_stakes", proposer_model="llama3.1:8b", signal_provider=provider)
    show("grounded  ", grounded)
    results["grounded"] = grounded

    # 2. The check passes, so no signal fires: accepted with no model call.
    good_draft = '{"name": "Ada Example", "email": "ada@example.com", "age": 36}'
    provider = StaticSignalProvider(tuple(check_against_schema(good_draft)))
    ungrounded = loop.run(good_draft, path_kind="high_stakes", proposer_model="llama3.1:8b", signal_provider=provider)
    show("ungrounded", ungrounded)
    results["ungrounded"] = ungrounded

    # 3. Same family: a llama critic for a llama proposer is refused before it runs.
    same_family_loop = VerifierLoop(critic=CallableCritic("llama3.2:3b", canned_critic_answer))
    try:
        same_family_loop.run(
            bad_draft,
            path_kind="high_stakes",
            proposer_model="llama3.1:8b",
            signal_provider=StaticSignalProvider(tuple(check_against_schema(bad_draft))),
        )
    except FamilyIndependenceError as exc:
        print(f"refused    : {type(exc).__name__}")
        results["refusal"] = exc

    return results


if __name__ == "__main__":
    main()
