"""Tests for grounded_critic.loop: the two invariants, pinned directly."""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

import grounded_critic.loop as loop_module
from grounded_critic import (
    UNGROUNDED_ACCEPT_REASON,
    BudgetPolicy,
    CriticVerdict,
    FamilyIndependenceError,
    SameFamilyError,
    Signal,
    StaticSignalProvider,
    UnknownFamilyError,
    VerifierLoop,
)


@dataclass
class RecordingCritic:
    """A Critic that records every call and returns a fixed verdict."""

    model: str
    decision: str = "reject"
    reasons: tuple[str, ...] = ("bad",)
    calls: list[dict[str, object]] = field(default_factory=list)

    def critique(
        self, draft_text: str, signal_summaries: list[str], trajectory_summary: str | None = None
    ) -> CriticVerdict:
        self.calls.append(
            {"draft_text": draft_text, "signal_summaries": signal_summaries, "trajectory_summary": trajectory_summary}
        )
        return CriticVerdict(decision=self.decision, reasons=self.reasons, raw_response="{}")


@dataclass
class CountingProvider:
    """A SignalProvider that records when collect() runs."""

    signals: tuple[Signal, ...]
    events: list[str]

    def collect(self) -> list[Signal]:
        self.events.append("collect")
        return list(self.signals)


_SIGNAL = Signal(source="json_schema", severity="block", code="missing_key", message="no email")


def _run(loop: VerifierLoop, signals: tuple[Signal, ...] = (_SIGNAL,), **kwargs: object):
    options: dict[str, object] = {"path_kind": "high_stakes", "proposer_model": "claude-opus"}
    options.update(kwargs)
    return loop.run("the draft", signal_provider=StaticSignalProvider(signals=signals), **options)  # type: ignore[arg-type]


@pytest.fixture
def family_checks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Count every family check the loop makes, then let the real check run."""
    calls: list[tuple[str, str]] = []
    real = loop_module.assert_independent

    def counting(proposer: str, critic: str, *, lineage=None) -> None:  # type: ignore[no-untyped-def]
        calls.append((proposer, critic))
        real(proposer, critic, lineage=lineage)

    monkeypatch.setattr(loop_module, "assert_independent", counting)
    return calls


class TestUngroundedAccept:
    """Invariant 1: no external signal means accept, with no critic call and no family check."""

    def test_no_signals_accepts_without_calling_the_critic(self, family_checks: list[tuple[str, str]]) -> None:
        critic = RecordingCritic(model="gemma3:27b")
        verdict = _run(VerifierLoop(critic=critic), signals=())

        assert verdict.decision == "accept"
        assert verdict.grounded is False
        assert verdict.signals == ()
        assert verdict.reasons == (UNGROUNDED_ACCEPT_REASON,)
        assert verdict.critic_model is None
        assert verdict.critic_raw_response == ""
        assert critic.calls == []  # the critic was never invoked
        assert family_checks == []  # and no family check was made

    def test_family_check_is_skipped_even_for_a_same_family_pair(self, family_checks: list[tuple[str, str]]) -> None:
        critic = RecordingCritic(model="qwen3:32b")
        verdict = _run(VerifierLoop(critic=critic), signals=(), proposer_model="qwen2.5:7b")
        assert verdict.decision == "accept"
        assert verdict.grounded is False
        assert family_checks == []

    def test_family_check_is_skipped_even_for_unknown_models(self, family_checks: list[tuple[str, str]]) -> None:
        critic = RecordingCritic(model="mystery-judge")
        verdict = _run(VerifierLoop(critic=critic), signals=(), proposer_model="private-tune")
        assert verdict.grounded is False
        assert critic.calls == [] and family_checks == []

    def test_a_provider_with_no_signals_is_enough(self) -> None:
        critic = RecordingCritic(model="gemma3:27b")
        events: list[str] = []
        verdict = VerifierLoop(critic=critic).run(
            "d",
            path_kind="routine",
            proposer_model="claude-opus",
            signal_provider=CountingProvider((), events),
        )
        assert verdict.grounded is False
        assert events == ["collect"]

    def test_ungrounded_accept_still_reports_budget_path_and_proposer(self) -> None:
        loop = VerifierLoop(critic=RecordingCritic(model="gemma3:27b"), budget=BudgetPolicy(high_stakes_multiplier=5.0))
        verdict = _run(loop, signals=())
        assert verdict.budget_multiplier == 5.0
        assert verdict.path_kind == "high_stakes"
        assert verdict.proposer_model == "claude-opus"


class TestGroundedCritique:
    def test_one_signal_invokes_the_critic_and_carries_its_decision(self) -> None:
        critic = RecordingCritic(model="gemma3:27b", decision="reject", reasons=("fabricated claim",))
        verdict = _run(VerifierLoop(critic=critic))

        assert verdict.decision == "reject"
        assert verdict.grounded is True
        assert verdict.signals == (_SIGNAL,)
        assert verdict.reasons == ("fabricated claim",)
        assert verdict.critic_model == "gemma3:27b"
        assert verdict.proposer_model == "claude-opus"
        assert verdict.critic_raw_response == "{}"
        assert len(critic.calls) == 1
        assert critic.calls[0]["draft_text"] == "the draft"
        assert critic.calls[0]["signal_summaries"] == [_SIGNAL.summary()]

    @pytest.mark.parametrize("decision", ["accept", "revise", "reject"])
    def test_every_decision_passes_through(self, decision: str) -> None:
        verdict = _run(VerifierLoop(critic=RecordingCritic(model="gemma3:27b", decision=decision)))
        assert verdict.decision == decision

    def test_two_signals_are_both_summarized_in_order(self) -> None:
        second = Signal(source="unit_tests", severity="warn", code="flaky", message="retry passed")
        critic = RecordingCritic(model="gemma3:27b")
        _run(VerifierLoop(critic=critic), signals=(_SIGNAL, second))
        assert critic.calls[0]["signal_summaries"] == [_SIGNAL.summary(), second.summary()]

    def test_signals_are_collected_first_and_exactly_once(self) -> None:
        events: list[str] = []

        class OrderedCritic(RecordingCritic):
            def critique(self, draft_text, signal_summaries, trajectory_summary=None):  # type: ignore[no-untyped-def]
                events.append("critique")
                return super().critique(draft_text, signal_summaries, trajectory_summary)

        VerifierLoop(critic=OrderedCritic(model="gemma3:27b")).run(
            "d",
            path_kind="routine",
            proposer_model="claude-opus",
            signal_provider=CountingProvider((_SIGNAL,), events),
        )
        assert events == ["collect", "critique"]

    def test_an_unknown_decision_from_a_custom_critic_becomes_revise(self) -> None:
        critic = RecordingCritic(model="gemma3:27b", decision="approve", reasons=("looks good",))
        verdict = _run(VerifierLoop(critic=critic))
        assert verdict.decision == "revise"
        assert verdict.reasons[0] == "looks good"
        assert "unrecognized decision 'approve'" in verdict.reasons[-1]

    @pytest.mark.parametrize(
        ("returned", "expected"),
        [
            ("abc", ("abc",)),  # one string is one reason, not three letters
            ("", ("",)),
            (b"abc", ("b'abc'",)),
            (None, ()),
            (["one", "two"], ("one", "two")),
            (("one",), ("one",)),
            ([], ()),
            ([1, None], ("1", "None")),
            ({"why": "x"}, ("{'why': 'x'}",)),
            (7, ("7",)),
            ((reason for reason in ("g1", "g2")), ("g1", "g2")),
        ],
    )
    def test_the_reasons_of_a_custom_critic_are_normalized(self, returned: object, expected: tuple[str, ...]) -> None:
        critic = RecordingCritic(model="gemma3:27b", decision="reject", reasons=returned)  # type: ignore[arg-type]
        verdict = _run(VerifierLoop(critic=critic))
        assert verdict.decision == "reject"
        assert verdict.reasons == expected

    def test_normalized_reasons_come_before_the_unrecognized_decision_note(self) -> None:
        critic = RecordingCritic(model="gemma3:27b", decision="approve", reasons="looks good")  # type: ignore[arg-type]
        verdict = _run(VerifierLoop(critic=critic))
        assert verdict.decision == "revise"
        assert verdict.reasons[0] == "looks good"
        assert len(verdict.reasons) == 2

    @pytest.mark.parametrize("bad", ["abc", None, {"source": "x"}, 5])
    def test_a_provider_returning_non_signals_is_a_type_error_before_any_check_or_call(
        self, bad: object, family_checks: list[tuple[str, str]]
    ) -> None:
        class Provider:
            def collect(self) -> list[object]:
                return [bad]

        critic = RecordingCritic(model="gemma3:27b")
        with pytest.raises(TypeError, match="must return Signal objects"):
            VerifierLoop(critic=critic).run(
                "d",
                path_kind="p",
                proposer_model="claude-opus",
                signal_provider=Provider(),  # type: ignore[arg-type]
            )
        assert critic.calls == [] and family_checks == []

    def test_the_critic_model_is_read_once_so_the_name_checked_is_the_name_recorded(self) -> None:
        reads: list[str] = []

        class Shifty(RecordingCritic):
            @property  # type: ignore[override]
            def model(self) -> str:
                reads.append("read")
                return "gemma3:27b" if len(reads) == 1 else "claude-opus"

            @model.setter
            def model(self, value: str) -> None:
                return None

        verdict = _run(VerifierLoop(critic=Shifty(model="ignored")))
        assert len(reads) == 1
        assert verdict.critic_model == "gemma3:27b"

    def test_critic_errors_propagate(self) -> None:
        class Failing:
            model = "gemma3:27b"

            def critique(self, draft_text, signal_summaries, trajectory_summary=None):  # type: ignore[no-untyped-def]
                raise ConnectionError("down")

        with pytest.raises(ConnectionError):
            _run(VerifierLoop(critic=Failing()))  # type: ignore[arg-type]


class TestTrajectorySummary:
    def test_summary_is_forwarded_and_flagged(self) -> None:
        critic = RecordingCritic(model="gemma3:27b")
        verdict = _run(VerifierLoop(critic=critic), trajectory_summary="step1 -> step2 -> proposed answer")
        assert verdict.trajectory_summarized is True
        assert critic.calls[0]["trajectory_summary"] == "step1 -> step2 -> proposed answer"

    def test_no_summary_is_flagged_false(self) -> None:
        critic = RecordingCritic(model="gemma3:27b")
        verdict = _run(VerifierLoop(critic=critic))
        assert verdict.trajectory_summarized is False
        assert critic.calls[0]["trajectory_summary"] is None

    def test_flag_is_set_on_the_ungrounded_path_too(self) -> None:
        verdict = _run(VerifierLoop(critic=RecordingCritic(model="gemma3:27b")), signals=(), trajectory_summary="s")
        assert verdict.trajectory_summarized is True

    def test_empty_summary_is_not_flagged(self) -> None:
        verdict = _run(VerifierLoop(critic=RecordingCritic(model="gemma3:27b")), trajectory_summary="")
        assert verdict.trajectory_summarized is False


class TestBudgetMultiplier:
    @pytest.mark.parametrize(("path_kind", "expected"), [("high_stakes", 3.0), ("routine", 1.0), ("anything", 1.0)])
    def test_default_policy_multipliers(self, path_kind: str, expected: float) -> None:
        verdict = _run(VerifierLoop(critic=RecordingCritic(model="gemma3:27b")), path_kind=path_kind)
        assert verdict.budget_multiplier == expected
        assert verdict.path_kind == path_kind

    def test_custom_policy_with_caller_defined_kinds(self) -> None:
        policy = BudgetPolicy(high_stakes_paths=frozenset({"customer_facing"}), high_stakes_multiplier=6.0)
        loop = VerifierLoop(critic=RecordingCritic(model="gemma3:27b"), budget=policy)
        assert _run(loop, path_kind="customer_facing").budget_multiplier == 6.0
        assert _run(loop, path_kind="batch").budget_multiplier == 1.0


class TestFamilyIndependence:
    """Invariant 2: the critic must verifiably come from a different family than the proposer."""

    def test_same_family_raises_before_any_critic_call(self, family_checks: list[tuple[str, str]]) -> None:
        critic = RecordingCritic(model="qwen3:32b")
        with pytest.raises(SameFamilyError):
            _run(VerifierLoop(critic=critic), proposer_model="qwen2.5:7b")
        assert critic.calls == []
        assert family_checks == [("qwen2.5:7b", "qwen3:32b")]

    def test_unknown_critic_family_fails_closed_before_any_critic_call(self) -> None:
        critic = RecordingCritic(model="un-catalogued-tune:7b")
        with pytest.raises(UnknownFamilyError):
            _run(VerifierLoop(critic=critic))
        assert critic.calls == []

    def test_unknown_proposer_family_fails_closed_before_any_critic_call(self) -> None:
        critic = RecordingCritic(model="gemma3:27b")
        with pytest.raises(UnknownFamilyError):
            _run(VerifierLoop(critic=critic), proposer_model="private-tune")
        assert critic.calls == []

    def test_both_errors_are_family_independence_errors(self) -> None:
        with pytest.raises(FamilyIndependenceError):
            _run(VerifierLoop(critic=RecordingCritic(model="qwen3:32b")), proposer_model="qwen2.5:7b")
        with pytest.raises(FamilyIndependenceError):
            _run(VerifierLoop(critic=RecordingCritic(model="mystery")))

    def test_cross_family_proceeds_and_the_check_runs_once(self, family_checks: list[tuple[str, str]]) -> None:
        critic = RecordingCritic(model="gemma3:27b")
        verdict = _run(VerifierLoop(critic=critic), proposer_model="qwen3:8b")
        assert verdict.grounded is True
        assert len(critic.calls) == 1
        assert family_checks == [("qwen3:8b", "gemma3:27b")]

    def test_hosted_proposer_label_is_independent_of_open_weight_critic(self) -> None:
        verdict = _run(VerifierLoop(critic=RecordingCritic(model="gemma3:27b")), proposer_model="claude-opus")
        assert verdict.grounded is True

    def test_lineage_resolves_a_fine_tuned_proposer(self) -> None:
        lineage = {"acme-tune-v1": "Qwen/Qwen2.5-7B-Instruct"}
        critic = RecordingCritic(model="gemma3:27b")
        verdict = _run(VerifierLoop(critic=critic), proposer_model="acme-tune-v1", lineage=lineage)
        assert verdict.grounded is True

    def test_lineage_can_expose_a_same_family_pair_the_names_hide(self) -> None:
        lineage = {"acme-tune-v1": "Qwen/Qwen2.5-7B-Instruct"}
        critic = RecordingCritic(model="qwen3:32b")
        with pytest.raises(SameFamilyError):
            _run(VerifierLoop(critic=critic), proposer_model="acme-tune-v1", lineage=lineage)
        assert critic.calls == []

    def test_lineage_is_forwarded_to_the_family_check(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[object] = []
        monkeypatch.setattr(loop_module, "assert_independent", lambda p, c, *, lineage=None: seen.append(lineage))
        lineage = {"tune": "gemma3"}
        _run(VerifierLoop(critic=RecordingCritic(model="gemma3:27b")), lineage=lineage)
        assert seen == [lineage]

    def test_without_lineage_the_same_fine_tune_fails_closed(self) -> None:
        with pytest.raises(UnknownFamilyError):
            _run(VerifierLoop(critic=RecordingCritic(model="gemma3:27b")), proposer_model="acme-tune-v1")
