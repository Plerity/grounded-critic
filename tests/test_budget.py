"""Tests for grounded_critic.budget."""

from __future__ import annotations

import dataclasses

import pytest

from grounded_critic import DEFAULT_BUDGET_POLICY, BudgetPolicy


class TestDefaults:
    def test_default_policy_values(self) -> None:
        assert DEFAULT_BUDGET_POLICY.high_stakes_paths == frozenset({"high_stakes"})
        assert DEFAULT_BUDGET_POLICY.high_stakes_multiplier == 3.0
        assert DEFAULT_BUDGET_POLICY.routine_multiplier == 1.0

    def test_default_path_kind_gets_the_high_stakes_multiplier(self) -> None:
        assert DEFAULT_BUDGET_POLICY.multiplier_for("high_stakes") == 3.0
        assert DEFAULT_BUDGET_POLICY.is_high_stakes("high_stakes") is True

    def test_other_kinds_get_the_routine_multiplier(self) -> None:
        assert DEFAULT_BUDGET_POLICY.multiplier_for("routine") == 1.0
        assert DEFAULT_BUDGET_POLICY.is_high_stakes("routine") is False

    def test_unknown_or_mistyped_kind_falls_back_to_routine(self) -> None:
        assert DEFAULT_BUDGET_POLICY.multiplier_for("hgih_stakes") == DEFAULT_BUDGET_POLICY.routine_multiplier

    def test_is_immutable(self) -> None:
        with pytest.raises(dataclasses.FrozenInstanceError):
            DEFAULT_BUDGET_POLICY.routine_multiplier = 2.0  # type: ignore[misc]


class TestCallerDefinedKinds:
    def test_custom_high_stakes_set(self) -> None:
        policy = BudgetPolicy(high_stakes_paths=frozenset({"customer_facing", "legal"}))
        assert policy.multiplier_for("customer_facing") == policy.high_stakes_multiplier
        assert policy.multiplier_for("legal") == policy.high_stakes_multiplier
        assert policy.multiplier_for("high_stakes") == policy.routine_multiplier  # the default name is not special

    def test_any_iterable_of_strings_is_stored_as_a_frozenset(self) -> None:
        policy = BudgetPolicy(high_stakes_paths=["a", "b"])  # type: ignore[arg-type]
        assert policy.high_stakes_paths == frozenset({"a", "b"})

    def test_a_single_string_is_rejected_not_split_into_letters(self) -> None:
        with pytest.raises(TypeError, match="single string"):
            BudgetPolicy(high_stakes_paths="high_stakes")  # type: ignore[arg-type]

    def test_non_string_members_rejected(self) -> None:
        with pytest.raises(TypeError, match="only strings"):
            BudgetPolicy(high_stakes_paths=frozenset({1}))  # type: ignore[arg-type]

    def test_empty_high_stakes_set_means_everything_is_routine(self) -> None:
        policy = BudgetPolicy(high_stakes_paths=frozenset())
        assert policy.multiplier_for("high_stakes") == policy.routine_multiplier


class TestMultiplierValidation:
    @pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf"), float("-inf")])
    def test_bad_high_stakes_multiplier_rejected(self, value: float) -> None:
        with pytest.raises(ValueError, match="high_stakes_multiplier"):
            BudgetPolicy(high_stakes_multiplier=value)

    @pytest.mark.parametrize("value", [0.0, -0.5, float("nan"), float("inf")])
    def test_bad_routine_multiplier_rejected(self, value: float) -> None:
        with pytest.raises(ValueError, match="routine_multiplier"):
            BudgetPolicy(routine_multiplier=value)

    def test_an_int_too_large_for_a_float_is_a_value_error(self) -> None:
        with pytest.raises(ValueError, match="high_stakes_multiplier"):
            BudgetPolicy(high_stakes_multiplier=2**2000)
        with pytest.raises(ValueError, match="routine_multiplier"):
            BudgetPolicy(routine_multiplier=-(2**2000))

    @pytest.mark.parametrize("value", ["3", None, True])
    def test_non_numbers_rejected(self, value: object) -> None:
        with pytest.raises(ValueError, match="high_stakes_multiplier"):
            BudgetPolicy(high_stakes_multiplier=value)  # type: ignore[arg-type]

    @pytest.mark.parametrize("value", [0.5, 1, 2.9, 5.1, 10.0, 100])
    def test_there_is_no_fixed_band(self, value: float) -> None:
        assert BudgetPolicy(high_stakes_multiplier=value).high_stakes_multiplier == value
