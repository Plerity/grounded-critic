"""Tests for grounded_critic.verdict."""

from __future__ import annotations

import dataclasses
import json

import pytest

from grounded_critic import DECISIONS, Signal, VerifierVerdict

_SIGNAL = Signal(source="json_schema", severity="block", code="c", message="m")


def _verdict(**overrides: object) -> VerifierVerdict:
    fields: dict[str, object] = {
        "decision": "accept",
        "grounded": True,
        "signals": (),
        "reasons": (),
        "budget_multiplier": 1.0,
        "path_kind": "routine",
    }
    fields.update(overrides)
    return VerifierVerdict(**fields)  # type: ignore[arg-type]


class TestValidation:
    def test_decisions_constant(self) -> None:
        assert DECISIONS == ("accept", "revise", "reject")

    @pytest.mark.parametrize("decision", ["accept", "revise", "reject"])
    def test_valid_decisions_accepted(self, decision: str) -> None:
        assert _verdict(decision=decision).decision == decision

    @pytest.mark.parametrize("decision", ["maybe", "", "ACCEPT"])
    def test_invalid_decision_rejected(self, decision: str) -> None:
        with pytest.raises(ValueError, match="accept/revise/reject"):
            _verdict(decision=decision)

    def test_is_immutable(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            _verdict().decision = "reject"  # type: ignore[misc]


class TestToDict:
    def test_grounded_verdict_serializes_all_fields(self) -> None:
        verdict = _verdict(
            decision="reject",
            signals=(_SIGNAL,),
            reasons=("fabricated claim",),
            budget_multiplier=3.0,
            path_kind="high_stakes",
            proposer_model="claude-opus",
            critic_model="gemma3:27b",
            trajectory_summarized=False,
            critic_raw_response='{"decision": "reject"}',
        )
        out = verdict.to_dict()
        assert out == {
            "decision": "reject",
            "grounded": True,
            "signals": [{"source": "json_schema", "severity": "block", "code": "c", "message": "m"}],
            "reasons": ["fabricated claim"],
            "budget_multiplier": 3.0,
            "path_kind": "high_stakes",
            "proposer_model": "claude-opus",
            "critic_model": "gemma3:27b",
            "trajectory_summarized": False,
            "critic_raw_response": '{"decision": "reject"}',
        }

    def test_ungrounded_verdict_omits_empty_raw_response(self) -> None:
        out = _verdict(grounded=False, reasons=("no signal fired",)).to_dict()
        assert "critic_raw_response" not in out
        assert out["critic_model"] is None
        assert out["signals"] == []

    def test_output_is_json_serializable(self) -> None:
        json.dumps(_verdict(signals=(_SIGNAL,), reasons=("r",)).to_dict())

    def test_raw_response_is_left_out_of_repr(self) -> None:
        assert "raw-text-marker" not in repr(_verdict(critic_raw_response="raw-text-marker"))
