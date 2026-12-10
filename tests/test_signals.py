"""Tests for grounded_critic.signals."""

from __future__ import annotations

import dataclasses

import pytest

from grounded_critic import Signal, SignalProvider, StaticSignalProvider, signals_from_checks


class TestSignal:
    def test_summary_format(self) -> None:
        s = Signal(source="json_schema", severity="block", code="missing_key", message="no 'email'")
        assert s.summary() == "[block/json_schema] missing_key: no 'email'"

    @pytest.mark.parametrize("severity", ["critical", "info", "error", "BLOCK", "", "warning"])
    def test_rejects_invalid_severity(self, severity: str) -> None:
        with pytest.raises(ValueError, match="severity"):
            Signal(source="x", severity=severity, code="c", message="m")

    @pytest.mark.parametrize("severity", ["block", "warn"])
    def test_accepts_the_two_severities(self, severity: str) -> None:
        assert Signal(source="x", severity=severity, code="c", message="m").severity == severity

    def test_is_immutable(self) -> None:
        s = Signal(source="x", severity="warn", code="c", message="m")
        with pytest.raises(dataclasses.FrozenInstanceError):
            s.code = "other"  # type: ignore[misc]


class TestStaticSignalProvider:
    def test_collect_returns_a_list_copy(self) -> None:
        sig = Signal(source="x", severity="warn", code="c", message="m")
        provider = StaticSignalProvider(signals=(sig,))
        out = provider.collect()
        assert out == [sig]
        out.append(sig)
        assert provider.collect() == [sig]  # mutating the result did not change the provider

    def test_empty_provider_collects_nothing(self) -> None:
        assert StaticSignalProvider(signals=()).collect() == []

    def test_a_list_is_stored_as_a_tuple(self) -> None:
        sig = Signal(source="x", severity="warn", code="c", message="m")
        provider = StaticSignalProvider(signals=[sig])  # type: ignore[arg-type]
        assert provider.signals == (sig,)

    def test_satisfies_the_provider_protocol(self) -> None:
        assert isinstance(StaticSignalProvider(signals=()), SignalProvider)


class TestSignalsFromChecks:
    def test_all_clear_yields_no_signals(self) -> None:
        assert signals_from_checks({"passed": True, "blocking": [], "warnings": []}, "src") == []

    def test_blocking_mappings_become_block_signals(self) -> None:
        checks = {
            "blocking": [{"code": "missing_key", "severity": "block", "message": "no email", "snippet": "x"}],
            "warnings": [],
        }
        assert signals_from_checks(checks, "json_schema") == [
            Signal(source="json_schema", severity="block", code="missing_key", message="no email")
        ]

    def test_blocking_string_becomes_a_block_signal_with_the_message(self) -> None:
        out = signals_from_checks({"blocking": ["too long"]}, "len")
        assert out == [Signal(source="len", severity="block", code="blocking", message="too long")]

    def test_warning_strings_become_warn_signals(self) -> None:
        out = signals_from_checks({"warnings": ["unusual phrasing"]}, "style")
        assert out == [Signal(source="style", severity="warn", code="warn", message="unusual phrasing")]

    def test_warning_mappings_keep_their_code(self) -> None:
        out = signals_from_checks({"warnings": [{"code": "dup", "message": "seen before"}]}, "dedupe")
        assert out == [Signal(source="dedupe", severity="warn", code="dup", message="seen before")]

    def test_mapping_without_code_or_message_gets_defaults(self) -> None:
        out = signals_from_checks({"blocking": [{}]}, "src")
        assert out == [Signal(source="src", severity="block", code="blocking", message="")]

    def test_tuples_are_accepted_like_lists(self) -> None:
        out = signals_from_checks({"blocking": ("b1", "b2"), "warnings": ("w",)}, "src")
        assert [(s.severity, s.message) for s in out] == [("block", "b1"), ("block", "b2"), ("warn", "w")]

    def test_blocking_comes_before_warnings(self) -> None:
        out = signals_from_checks({"warnings": ["w"], "blocking": ["b"]}, "src")
        assert [s.severity for s in out] == ["block", "warn"]

    def test_missing_keys_and_none_default_to_empty(self) -> None:
        assert signals_from_checks({}, "src") == []
        assert signals_from_checks({"blocking": None, "warnings": None}, "src") == []

    def test_a_bare_string_list_value_is_rejected_not_split_into_characters(self) -> None:
        with pytest.raises(TypeError, match="blocking"):
            signals_from_checks({"blocking": "oops"}, "src")

    def test_non_mapping_checks_rejected(self) -> None:
        with pytest.raises(TypeError, match="mapping"):
            signals_from_checks(["a"], "src")  # type: ignore[arg-type]
