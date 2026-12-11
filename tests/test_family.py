"""Tests for grounded_critic.family."""

from __future__ import annotations

from collections.abc import Iterator
import itertools
import re
import string
import sys
import unicodedata

import pytest

import grounded_critic.family as family_module
from grounded_critic import (
    KNOWN_FAMILIES,
    FamilyIndependenceError,
    SameFamilyError,
    UnknownFamilyError,
    assert_independent,
    clear_registered_lineage,
    model_family,
    register_lineage,
    resolve_base_model,
)


def test_known_families_are_the_makers() -> None:
    assert KNOWN_FAMILIES == frozenset(
        {
            "openai",
            "google",
            "anthropic",
            "meta",
            "alibaba",
            "mistral",
            "deepseek",
            "nvidia",
            "zhipu",
            "microsoft",
            "ibm",
            "ai2",
            "cohere",
            "moonshot",
        }
    )


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        ("qwen3:8b", "alibaba"),
        ("qwen2.5:14b", "alibaba"),
        ("gemma3:27b", "google"),
        ("gpt-oss:120b", "openai"),
        ("llama3.1:70b", "meta"),
        ("mistral", "mistral"),
    ],
)
def test_model_family_extraction(tag: str, expected: str) -> None:
    assert model_family(tag) == expected


@pytest.mark.parametrize(
    ("tag", "expected"),
    [
        # one label per maker; lineage, not version digits or branding
        ("qwen3-coder:30b", "alibaba"),
        ("qwen3-vl:8b", "alibaba"),
        ("qwen3.8:27b", "alibaba"),
        ("qwq:32b", "alibaba"),
        ("Qwen/Qwen2.5-7B-Instruct", "alibaba"),
        ("deepseek-r1:32b", "deepseek"),
        ("deepseek-coder:6.7b", "deepseek"),
        ("nemotron-3-nano:30b-a3b-fp16", "nvidia"),
        ("glm-4.5-air:q4km-eval", "zhipu"),
        ("gemma4:26b", "google"),
        ("gemma3n:e2b", "google"),
        ("embeddinggemma:300m", "google"),
        ("gemini-2.5-pro", "google"),
        ("llama4:scout", "meta"),
        ("codellama:13b", "meta"),
        ("meta-llama/Llama-3.1-8B-Instruct", "meta"),
        ("mixtral:8x7b", "mistral"),
        ("devstral:24b", "mistral"),
        ("codestral:22b", "mistral"),
        ("ministral-3:8b", "mistral"),
        ("magistral:24b", "mistral"),
        ("pixtral-12b-2409", "mistral"),
        ("mistralai/Mistral-7B-Instruct-v0.3", "mistral"),
        ("phi4:14b", "microsoft"),
        ("phi-3-mini", "microsoft"),
        ("granite4:3b", "ibm"),
        ("olmo2:7b", "ai2"),
        ("command-r-plus", "cohere"),
        ("command-r7b", "cohere"),
        ("aya-expanse:8b", "cohere"),
        ("claude-opus", "anthropic"),
        ("kimi-k2.6", "moonshot"),
        ("gpt-4o", "openai"),
        ("gpt-5-mini", "openai"),
        ("gpt-3.5-turbo", "openai"),
        ("gpt-4", "openai"),
        ("gpt-4.1", "openai"),
        ("gpt-4.5-preview", "openai"),
        ("gpt-4-0613", "openai"),
        ("gpt-4o-2024-08-06", "openai"),
        ("gpt-6.2-sol", "openai"),
        ("gpt-5.6-luna", "openai"),
        ("openai/gpt-5-mini", "openai"),
        ("chatgpt-4o-latest", "openai"),
        ("gpt-audio-mini", "openai"),
        ("NVIDIA-Nemotron-3-Nano-30B-A3B-BF16", "nvidia"),
        ("nvidia/NVIDIA-Nemotron-Nano-9B-v2", "nvidia"),
        ("CohereLabs/c4ai-command-r-plus", "cohere"),
        ("c4ai-command-r-v01", "cohere"),
        ("command-a", "cohere"),
        ("command-a-03-2025", "cohere"),
        ("zai-org/chatglm3-6b", "zhipu"),
        ("paligemma-3b-pt-224", "google"),
        ("functiongemma-270m-it", "google"),
        ("shieldgemma-2b", "google"),
        ("cellgemma-e4b", "google"),
        ("voxtral-mini-3b-2507", "mistral"),
        ("Qwen/QVQ-72B-Preview", "alibaba"),
        ("allenai/Molmo-7B-D-0924", "ai2"),
        ("hf.co/Qwen/Qwen3-8B-GGUF:Q4_K_M", "alibaba"),
        ("qwen3@sha256:abcd", "alibaba"),
        ("qwen3:8b-q4_K_M", "alibaba"),
        ("llama3.1:8b-instruct-q4_0", "meta"),
        ("gemma3:27b-it-qat", "google"),
        ("qwen_7b", "alibaba"),
        ("QWEN3:8B", "alibaba"),  # case-insensitive
        ("  gemma3:27b  ", "google"),  # surrounding whitespace
        ("registry.example.com/library/qwen3:8b", "alibaba"),  # registry path
        ("localhost:5000/library/qwen3:8b", "alibaba"),  # registry host with a port
    ],
)
def test_model_family_is_one_label_per_maker(tag: str, expected: str) -> None:
    assert model_family(tag) == expected


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        # the maker labels themselves
        ("openai", "openai"),
        ("google", "google"),
        ("anthropic", "anthropic"),
        ("meta", "meta"),
        ("alibaba", "alibaba"),
        ("mistral", "mistral"),
        ("deepseek", "deepseek"),
        ("nvidia", "nvidia"),
        ("zhipu", "zhipu"),
        ("microsoft", "microsoft"),
        ("ibm", "ibm"),
        ("ai2", "ai2"),
        ("cohere", "cohere"),
        ("moonshot", "moonshot"),
        # the older words for a line of models still work as declared labels
        ("qwen", "alibaba"),
        ("gemma", "google"),
        ("gemini", "google"),
        ("llama", "meta"),
        ("claude", "anthropic"),
        ("gpt", "openai"),
        ("gpt-oss", "openai"),
        ("nemotron", "nvidia"),
        ("glm", "zhipu"),
        ("phi", "microsoft"),
        ("granite", "ibm"),
        ("olmo", "ai2"),
        ("kimi", "moonshot"),
    ],
)
def test_labels_and_old_family_words_map_through_the_table(label: str, expected: str) -> None:
    assert model_family(label) == expected


def test_old_family_word_as_the_critic_or_the_proposer_still_works() -> None:
    assert_independent("qwen", "gemma3:27b")
    assert_independent("gemma3:27b", "qwen")
    with pytest.raises(SameFamilyError):
        assert_independent("qwen", "qwen3:8b")
    with pytest.raises(SameFamilyError):
        assert_independent("alibaba", "qwen3:8b")


def test_old_family_word_as_a_lineage_value_still_works() -> None:
    assert model_family("tune-x", lineage={"tune-x": "qwen"}) == "alibaba"
    assert model_family("tune-x", lineage={"tune-x": "gemma"}) == "google"
    assert_independent("tune-x", "gemma3:27b", lineage={"tune-x": "qwen"})
    with pytest.raises(SameFamilyError):
        assert_independent("tune-x", "gemini-2.5-pro", lineage={"tune-x": "gemma"})


def test_a_label_is_matched_as_a_whole_name_only() -> None:
    for name in ("meta-foo", "google-tune", "ibm-model", "openai-compatible-x", "cohere-x", "ai2x"):
        assert model_family(name) not in KNOWN_FAMILIES, name


@pytest.mark.parametrize("tag", ["o1", "o3", "o3-mini", "o4-mini", "o1-preview", "o3-pro", "O3-Mini", "openai/o4-mini"])
def test_openai_o_series_is_family_openai(tag: str) -> None:
    assert model_family(tag) == "openai"


@pytest.mark.parametrize("tag", ["o3b", "o3d-tool", "o365", "o365-assistant", "o", "o0", "o3x", "ollama", "oss-model"])
def test_o_series_pattern_is_anchored(tag: str) -> None:
    assert model_family(tag) not in KNOWN_FAMILIES


@pytest.mark.parametrize(
    ("proposer", "critic"),
    [
        ("o3-mini", "gpt-oss:20b"),  # the o-series and the open-weight line share a maker
        ("gpt-4.1", "gpt-oss:20b"),
        ("o3-mini", "gpt-4.1"),
        ("gemini-2.5-pro", "gemma3:27b"),  # Gemini and Gemma share a maker
        ("gemma3:27b", "embeddinggemma:300m"),
        ("llama3.1:70b", "codellama:13b"),
        ("qwq:32b", "qwen3:8b"),
        ("mixtral:8x7b", "devstral:24b"),
    ],
)
def test_one_makers_separate_lines_are_the_same_family(proposer: str, critic: str) -> None:
    with pytest.raises(SameFamilyError):
        assert_independent(proposer, critic)
    with pytest.raises(SameFamilyError):
        assert_independent(critic, proposer)


@pytest.mark.parametrize(
    "tag",
    [
        "phish-detector",
        "phishing:7b",
        "llamafile",
        "tinyllama",
        "commander-7b",
        "command-line-helper",
        "gptq-model",
        "gpt4all-j",
        "gpt-j-6b",
        "gpt-neox-20b",
        "gpt-neo-1.3b",
        "ayahuasca",
        "claudette",
        "command-reasoner",
        "command-rx",
        "qwen\u0435n",  # a Cyrillic letter after the prefix is still a letter
        "gemma\u00e93",
        "Qwen\u00e9",
    ],
)
def test_prefixes_match_only_at_a_name_boundary(tag: str) -> None:
    """A short prefix that merely begins a longer unrelated word must not place the model."""
    assert model_family(tag) not in KNOWN_FAMILIES


@pytest.mark.parametrize(
    "tag",
    [
        "grok-4",
        "grok",
        "xai",
        "janus-pro-7b",
        "orca-2-13b",
        "mamba-codestral-7b-v0.1",
    ],
)
def test_families_whose_maker_was_not_confirmed_are_left_out(tag: str) -> None:
    assert model_family(tag) not in KNOWN_FAMILIES
    with pytest.raises(UnknownFamilyError):
        assert_independent(tag, "claude-opus")


def test_unknown_name_is_returned_normalized() -> None:
    assert model_family("Some-Org/Tune-X:v2") == "tune-x"


def test_same_family_raises() -> None:
    with pytest.raises(SameFamilyError):
        assert_independent("qwen3:8b", "qwen2.5:14b")


def test_cross_family_passes() -> None:
    assert_independent("qwen3:8b", "gemma3:27b")


def test_all_errors_share_the_base_class() -> None:
    assert issubclass(SameFamilyError, FamilyIndependenceError)
    assert issubclass(UnknownFamilyError, FamilyIndependenceError)
    with pytest.raises(FamilyIndependenceError):
        assert_independent("qwen3:8b", "qwen2.5:14b")
    with pytest.raises(FamilyIndependenceError):
        assert_independent("qwen3:8b", "mystery:7b")


def test_same_family_message_names_both_models_and_the_family() -> None:
    with pytest.raises(SameFamilyError) as info:
        assert_independent("gpt-oss:120b", "o3-mini")
    message = str(info.value)
    assert "self-preference" in message
    assert "'gpt-oss:120b'" in message
    assert "'o3-mini'" in message
    assert "family 'openai'" in message


def test_messages_carry_no_measurement_claims() -> None:
    with pytest.raises(SameFamilyError) as info:
        assert_independent("qwen3:8b", "qwen2.5:14b")
    message = str(info.value)
    assert "measured" not in message
    assert "pts" not in message
    assert "+" not in message


class TestFailClosed:
    def test_unknown_proposer_raises(self) -> None:
        with pytest.raises(UnknownFamilyError, match="cannot verify"):
            assert_independent("some-private-tune-v1", "gpt-oss:20b")

    def test_unknown_critic_raises(self) -> None:
        with pytest.raises(UnknownFamilyError, match="cannot verify"):
            assert_independent("qwen3:8b", "mystery-judge:7b")

    def test_both_unknown_raises_unknown_not_same(self) -> None:
        with pytest.raises(UnknownFamilyError) as info:
            assert_independent("mystery:1b", "mystery:2b")
        assert "proposer 'mystery:1b'" in str(info.value)
        assert "critic 'mystery:2b'" in str(info.value)

    def test_empty_name_is_unknown(self) -> None:
        with pytest.raises(UnknownFamilyError):
            assert_independent("", "gemma3:27b")

    def test_non_string_name_is_a_type_error(self) -> None:
        with pytest.raises(TypeError):
            assert_independent(None, "gemma3:27b")  # type: ignore[arg-type]

    def test_error_message_names_the_way_out(self) -> None:
        with pytest.raises(UnknownFamilyError, match="lineage"):
            assert_independent("tune-x", "gemma3:27b")


class TestNamesThatCarryTwoMakers:
    """A name that says two lineages is refused until a lineage is declared."""

    @pytest.mark.parametrize(
        ("name", "makers"),
        [
            ("deepseek-r1-distill-qwen-7b", ("deepseek", "alibaba")),
            ("DeepSeek-R1-Distill-Llama-70B", ("deepseek", "meta")),
            ("llama-3.1-nemotron-70b-instruct", ("meta", "nvidia")),
            ("deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", ("deepseek", "alibaba")),
            ("qwen3-gemma_merge.v2", ("alibaba", "google")),
        ],
    )
    def test_two_makers_in_one_name_resolve_to_unknown(self, name: str, makers: tuple[str, ...]) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError) as info:
            assert_independent(name, "claude-opus")
        message = str(info.value)
        for maker in makers:
            assert maker in message
        assert "more than one maker" in message
        assert "refused until its lineage is declared" in message

    def test_the_critic_side_is_checked_too(self) -> None:
        with pytest.raises(UnknownFamilyError, match="critic 'deepseek-r1-distill-qwen-7b'"):
            assert_independent("claude-opus", "deepseek-r1-distill-qwen-7b")

    def test_model_family_returns_the_normalized_name(self) -> None:
        assert model_family("Org/DeepSeek-R1-Distill-Qwen-7B:q4") == "deepseek-r1-distill-qwen-7b"

    def test_not_even_a_pair_of_different_makers_passes_by_accident(self) -> None:
        """The name hides which maker's lineage the output would be recognized by, whoever the critic is."""
        for critic in ("gemma3:27b", "claude-opus", "mistral", "qwen3:8b", "deepseek-r1:32b"):
            with pytest.raises(UnknownFamilyError):
                assert_independent("deepseek-r1-distill-qwen-7b", critic)

    def test_a_declared_lineage_wins_first(self) -> None:
        lineage = {"deepseek-r1-distill-qwen-7b": "Qwen/Qwen2.5-Math-7B"}
        assert model_family("deepseek-r1-distill-qwen-7b", lineage=lineage) == "alibaba"
        assert_independent("deepseek-r1-distill-qwen-7b", "gemma3:27b", lineage=lineage)
        with pytest.raises(SameFamilyError):
            assert_independent("deepseek-r1-distill-qwen-7b", "qwen3:8b", lineage=lineage)

    def test_a_declared_maker_label_resolves_the_ambiguity_either_way(self) -> None:
        assert model_family("llama-3.1-nemotron-70b-instruct", lineage={"llama-3.1-nemotron-70b-instruct": "nvidia"}) == "nvidia"
        assert model_family("llama-3.1-nemotron-70b-instruct", lineage={"llama-3.1-nemotron-70b-instruct": "meta"}) == "meta"

    def test_a_registered_lineage_resolves_it_too(self) -> None:
        register_lineage({"deepseek-r1-distill-qwen-7b": "deepseek"})
        assert model_family("deepseek-r1-distill-qwen-7b") == "deepseek"
        assert_independent("deepseek-r1-distill-qwen-7b", "gemma3:27b")

    def test_a_declared_base_that_itself_names_two_makers_stays_unknown(self) -> None:
        lineage = {"tune-x": "deepseek-r1-distill-qwen-7b"}
        assert model_family("tune-x", lineage=lineage) == "tune-x"
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent("tune-x", "gemma3:27b", lineage=lineage)

    @pytest.mark.parametrize(
        "name",
        [
            "gemma-gemini-x",  # one maker twice
            "gemini-2.5-flash-gemma",
            "qwen2.5-qwq-merge",
            "llama-3-codellama-mix",
            "mixtral-8x7b-instruct-v0.1",
            "gpt-4o-mini",
            "gpt-oss-20b",
            "o4-mini-deep-research",
            "meta-llama-3-8b",
            "command-r-plus-08-2024",
            "olmo-2-0325-32b-instruct",
        ],
    )
    def test_the_same_maker_twice_in_one_name_is_not_ambiguous(self, name: str) -> None:
        assert model_family(name) in KNOWN_FAMILIES
        assert_independent(name, "claude-opus" if model_family(name) != "anthropic" else "gemma3:27b")

    def test_the_two_makers_example_with_one_maker_resolves(self) -> None:
        assert model_family("gemma-gemini-x") == "google"
        with pytest.raises(SameFamilyError):
            assert_independent("gemma-gemini-x", "gemini-2.5-pro")

    def test_a_token_only_counts_at_a_name_boundary(self) -> None:
        # "qwenlike" is not the Qwen prefix at a boundary; "foo-qwen" is a token.
        assert model_family("deepseek-qwenlike-7b") == "deepseek"
        assert model_family("deepseek-r1-distill-qwen2.5-7b") not in KNOWN_FAMILIES
        assert model_family("deepseek-qwen_7b") not in KNOWN_FAMILIES
        assert model_family("deepseek-r1-distill_qwen.7b") not in KNOWN_FAMILIES
        assert model_family("deepseek-distillqwen-7b") == "deepseek"

    def test_a_second_maker_in_the_org_path_is_not_part_of_the_name(self) -> None:
        assert model_family("qwen/deepseek-coder-6.7b") == "deepseek"

    def test_a_name_that_does_not_begin_with_a_known_family_stays_unknown_even_with_one_token(self) -> None:
        assert model_family("acme-qwen-tune") not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError):
            assert_independent("acme-qwen-tune", "gemma3:27b")

    def test_a_name_with_two_makers_after_an_unknown_start_names_both(self) -> None:
        with pytest.raises(UnknownFamilyError, match="alibaba and google"):
            assert_independent("acme-qwen-gemma-tune", "claude-opus")


class TestTagsThatCarryTwoMakers:
    """The ``:tag`` is part of what a name says: Ollama's distill tags name both makers in the tag."""

    @pytest.mark.parametrize(
        ("proposer", "critic"),
        [
            ("deepseek-r1:7b-qwen-distill-q4_K_M", "qwen2.5:7b"),
            ("deepseek-r1:8b-llama-distill-q4_K_M", "llama3.1:8b"),
            ("deepseek-r1:14b-qwen-distill-fp16", "gemma3:27b"),
            ("deepseek-r1:70b-llama-distill-q8_0", "claude-opus"),
        ],
    )
    def test_a_distill_tag_that_names_the_second_maker_is_refused(self, proposer: str, critic: str) -> None:
        with pytest.raises(UnknownFamilyError) as info:
            assert_independent(proposer, critic)
        message = str(info.value)
        assert "more than one maker" in message
        assert "deepseek" in message
        assert ("alibaba" in message) or ("meta" in message)
        with pytest.raises(UnknownFamilyError):
            assert_independent(critic, proposer)

    def test_the_same_model_spelled_two_ways_is_refused_both_ways(self) -> None:
        for spelling in ("deepseek-r1-distill-qwen-7b", "deepseek-r1:7b-qwen-distill-q4_K_M"):
            with pytest.raises(UnknownFamilyError):
                assert_independent(spelling, "qwen2.5:7b")

    def test_model_family_of_such_a_tag_is_unknown(self) -> None:
        assert model_family("deepseek-r1:7b-qwen-distill-q4_K_M") not in KNOWN_FAMILIES

    def test_a_declared_lineage_wins_over_the_tag(self) -> None:
        lineage = {"deepseek-r1": "qwen"}  # the key ignores the tag, so it covers every deepseek-r1 tag
        assert model_family("deepseek-r1:7b-qwen-distill-q4_K_M", lineage=lineage) == "alibaba"
        with pytest.raises(SameFamilyError):
            assert_independent("deepseek-r1:7b-qwen-distill-q4_K_M", "qwen2.5:7b", lineage=lineage)
        assert_independent("deepseek-r1:7b-qwen-distill-q4_K_M", "gemma3:27b", lineage=lineage)

    def test_a_tag_that_repeats_the_same_maker_is_not_ambiguous(self) -> None:
        assert model_family("qwen3:8b-qwq-q4_K_M") == "alibaba"
        assert model_family("gemma3:27b-gemini-style") == "google"

    def test_a_tag_naming_a_maker_with_an_unknown_name_stays_unknown_and_names_both(self) -> None:
        with pytest.raises(UnknownFamilyError, match="alibaba and google"):
            assert_independent("acme-tune:qwen-gemma", "claude-opus")

    def test_the_tag_of_a_declared_base_is_scanned_too(self) -> None:
        lineage = {"acme-tune-x": "deepseek-r1:7b-qwen-distill-q4_K_M"}
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent("acme-tune-x", "gemma3:27b", lineage=lineage)

    @pytest.mark.parametrize(
        "name",
        ["qwen3:8b", "llama3.1:70b-instruct-q4_0", "mistral:7b-instruct-v0.3-q4_0", "phi3:mini", "gemma3:27b-it-qat",
         "deepseek-r1:671b", "granite3.3:8b", "olmo2:7b-1124-instruct", "qwen3@sha256:abcdef0123456789"],
    )
    def test_ordinary_tags_do_not_make_a_name_ambiguous(self, name: str) -> None:
        assert model_family(name) in KNOWN_FAMILIES

    def test_a_distill_whose_name_and_tag_hide_the_other_maker_is_taken_at_its_word(self) -> None:
        """Documented limit: ``deepseek-r1:7b`` is a Qwen distill on Ollama, and nothing in the text says so."""
        assert model_family("deepseek-r1:7b") == "deepseek"
        assert_independent("deepseek-r1:7b", "qwen2.5:7b")  # passes; declare lineage={"deepseek-r1": "qwen"}


class TestOpenAINaming:
    """``gpt`` is OpenAI's naming (``gpt-`` plus a version); community models that start with the letters are unknown."""

    @pytest.mark.parametrize(
        "name",
        [
            "gpt4-x-alpaca",
            "anon8231489123/gpt4-x-alpaca-13b-native-4bit-128g",
            "erwanf/gpt2-mini",
            "gpt2",
            "gpt2-chinese-cluecorpussmall",
            "gpt3-finnish-small",
            "gpt-4chan",
            "gpt4all",
            "gpt4all-13b",
            "gpt-4all-j",
            "gpt4",
            "gpt-j",
            "gpt-neox-20b",
        ],
    )
    def test_community_models_are_unknown_not_openai(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError):
            assert_independent(name, "llama3.1:8b")

    @pytest.mark.parametrize(
        "name",
        ["gpt-4", "gpt-4o", "gpt-4.1", "gpt-3.5-turbo", "gpt-35-turbo", "gpt-5", "gpt-5.1-codex-max", "gpt-6.2-sol", "chatgpt-4o-latest"],
    )
    def test_openai_names_are_openai(self, name: str) -> None:
        assert model_family(name) == "openai"
        with pytest.raises(SameFamilyError):
            assert_independent(name, "o3-mini")


class TestTokenSeparators:
    """Hyphen, underscore, dot, space, plus and comma separate the tokens of a name."""

    @pytest.mark.parametrize(
        "name",
        [
            "deepseek.qwen3",
            "deepseek-qwen3",
            "deepseek_qwen3",
            "DeepSeek R1 Distill Qwen 7B",
            "deepseek r1 distill qwen",
            "llama3+qwen2",
            "qwen3,llama3",
            "gemma3 llama3",
            "mistral-7b+gemma-2b",
        ],
    )
    def test_each_separator_exposes_a_second_maker(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent(name, "claude-opus")

    @pytest.mark.parametrize("name", ["qwen3", "Qwen 3 7B", "llama 3.1 70b", "gemma+gemini", "gemma,gemini", "qwen.qwq"])
    def test_separators_between_one_makers_tokens_change_nothing(self, name: str) -> None:
        assert model_family(name) in KNOWN_FAMILIES

    def test_a_separator_does_not_make_a_letter_boundary(self) -> None:
        assert model_family("deepseek qwenlike") == "deepseek"
        assert model_family("deepseek+qwenlike") == "deepseek"

    @pytest.mark.parametrize(
        "name",
        [
            "DeepSeek\u2011R1\u2011Distill\u2011Qwen\u20117B",  # U+2011 non-breaking hyphens
            "DeepSeek-R1-Distill\u2013Qwen-7B",  # en dash
            "DeepSeek-R1-Distill\u2014Qwen-7B",  # em dash
            "DeepSeek-R1-Distill\u2212Qwen-7B",  # minus sign
            "DeepSeek R1 (Qwen distill)",  # parentheses
            "DeepSeek R1 [Qwen distill]",
            "deepseek-r1-distill\tqwen-7b",  # tab
            "deepseek-r1-distill\nqwen-7b",  # newline
            "deepseek-r1-distill\u00a0\u00a0qwen",  # no-break spaces
            "deepseek-r1-distill\u3000qwen",  # ideographic space
            "deepseek-r1:7b-distill:qwen",  # a second colon in the tag
            "deepseek-r1:7b:qwen-distill",
        ],
    )
    def test_the_reported_distill_spellings_are_refused(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent(name, "qwen2.5:7b")
        with pytest.raises(UnknownFamilyError):
            assert_independent("qwen2.5:7b", name)

    def test_the_llama_distill_with_a_non_breaking_hyphen_is_refused(self) -> None:
        with pytest.raises(UnknownFamilyError):
            assert_independent("DeepSeek-R1-Distill\u2011Llama-8B", "llama3.1:8b")

    def test_every_non_alphanumeric_character_ends_a_token(self) -> None:
        """Every ASCII punctuation and whitespace character, and a spread of Unicode ones, exposes the second maker."""
        separators = [c for c in string.punctuation + string.whitespace if c not in "/"]
        separators += ["\u2010", "\u2011", "\u2012", "\u2013", "\u2014", "\u2212", "\u00a0", "\u2003", "\u3000",
                       "\uff0d", "\u00b7", "\u2022", "\u30fb", "\u200b"]
        assert len(separators) > 40
        for sep in separators:
            name = f"deepseek{sep}qwen3"
            assert model_family(name) not in KNOWN_FAMILIES, repr(sep)
            # The refusal must come from seeing BOTH makers: a glued word (``deepseekqwen3``) is
            # unknown too, but names no maker and gives no "more than one maker" message.
            with pytest.raises(UnknownFamilyError, match="deepseek and alibaba"):
                assert_independent(name, "claude-opus")

    def test_a_letter_or_digit_never_ends_a_token(self) -> None:
        for glue in ("a", "z", "0", "9", "\u00e9", "\u0435", "\u4e2d"):
            assert model_family(f"deepseek-x{glue}qwen3") == "deepseek", repr(glue)

    def test_the_same_maker_across_any_separator_is_not_ambiguous(self) -> None:
        for sep in ("\u2011", "\u2013", "(", "\t", "\u00a0", ":", "|", "~"):
            assert model_family(f"qwen{sep}qwq") == "alibaba", repr(sep)


class TestUnplacedNamesNeverReadAsAFamily:
    """``model_family`` of a name it cannot place is never a member of ``KNOWN_FAMILIES``."""

    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("mistral:7b-llama2", "unknown:mistral"),
            ("deepseek:7b-qwen-distill", "unknown:deepseek"),
            ("google:foo-qwen", "unknown:google"),
            ("meta:qwen3-tune", "unknown:meta"),
            ("openai:x-gemma", "unknown:openai"),
        ],
    )
    def test_an_ambiguous_name_whose_bare_name_is_a_label(self, name: str, expected: str) -> None:
        assert model_family(name) == expected
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent(name, "claude-opus")

    def test_a_label_whose_declared_base_is_unknown(self) -> None:
        assert model_family("qwen", lineage={"qwen": "some-private-base"}) == "qwen"  # an old line word is not a label
        assert model_family("alibaba", lineage={"alibaba": "some-private-base"}) == "unknown:alibaba"
        assert model_family("alibaba", lineage={"alibaba": "x:alibaba"}) == "unknown:alibaba"

    def test_other_unknown_names_are_still_returned_normalized(self) -> None:
        assert model_family("Some-Org/Tune-Y:v2") == "tune-y"
        assert model_family("acme-qwen-tune") == "acme-qwen-tune"

    @pytest.mark.parametrize("label", sorted(KNOWN_FAMILIES))
    def test_every_label_resolves_through_the_table_not_through_the_fallback(self, label: str) -> None:
        """Without the fallback reading as a family, a label missing from the table fails here."""
        assert model_family(label) == label
        with pytest.raises(SameFamilyError):
            assert_independent(label, label)
        with pytest.raises(SameFamilyError):
            assert_independent(label.upper(), label)


class TestMakersNamedByVariantsTheTableLeavesOut:
    """A variant the table cannot place is unknown as the first token, and still counts as a mention elsewhere."""

    @pytest.mark.parametrize(
        ("name", "makers"),
        [
            ("deepseek-coder-codegemma-merge", "deepseek and google"),
            ("qwen3-t5gemma-tune", "alibaba and google"),
            ("llama-3-translategemma-mix", "meta and google"),
            ("mistral-7b-xgemma", "mistral and google"),
            ("qwen3-codegemma:7b", "alibaba and google"),
            ("qwen3:8b-t5gemma", "alibaba and google"),
            ("codegemma-qwen", "google and alibaba"),
        ],
    )
    def test_a_gemma_variant_counts_as_a_google_mention(self, name: str, makers: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match=makers):
            assert_independent(name, "claude-opus")
        with pytest.raises(UnknownFamilyError):
            assert_independent(name, "gemma3:27b")

    @pytest.mark.parametrize("name", ["xgemma", "gemmax:7b", "acmegemma"])
    def test_a_gemma_variant_alone_stays_unknown_not_google(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError):
            assert_independent(name, "claude-opus")

    @pytest.mark.parametrize("name", ["translategemma-4b-it", "t5gemma-2b", "T5Gemma-2-1B", "google/translategemma-27b-it"])
    def test_the_variants_named_on_the_deepmind_gemma_page_are_google(self, name: str) -> None:
        assert model_family(name) == "google"
        with pytest.raises(SameFamilyError):
            assert_independent(name, "gemini-2.5-pro")

    @pytest.mark.parametrize(
        "name",
        ["qwen3-dolphin-tune", "qwen3-graphic-x", "qwen3-kayak", "qwen3-gemmaish", "qwen3-xgemmax", "qwen3-philosophy"],
    )
    def test_a_word_that_merely_contains_a_family_name_is_not_a_mention(self, name: str) -> None:
        assert model_family(name) == "alibaba"

    def test_the_listed_variants_are_still_labelled_and_still_counted(self) -> None:
        assert model_family("paligemma-3b") == "google"
        assert model_family("qwen3-paligemma") not in KNOWN_FAMILIES

    def test_dolphingemma_is_google(self) -> None:
        assert model_family("dolphingemma") == "google"
        assert model_family("dolphingemma:latest") == "google"
        assert model_family("DolphinGemma-1b") == "google"
        with pytest.raises(SameFamilyError):
            assert_independent("dolphingemma", "gemini-2.5-pro")


class TestMakerWordsAsTokens:
    """A maker label counts as a second maker at any token position; as the whole name it is a declared label."""

    @pytest.mark.parametrize(
        "name",
        [
            "qwen3-openai-tune",
            "qwen3-google-distill",
            "qwen3-anthropic-tune",
            "llama3-microsoft-tune",
            "deepseek-r1-distill-meta-7b",
            "gemma3-nvidia-x",
            "qwen3-ibm",
            "qwen3-ai2-tune",
            "qwen3 cohere x",
            "qwen3+moonshot",
            "qwen3(zhipu)",
        ],
    )
    def test_a_maker_word_in_the_middle_is_a_second_maker(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent(name, "claude-opus")

    @pytest.mark.parametrize("name", ["qwen3-alibaba-tune", "llama3-meta-tune", "gemma3-google-x", "gpt-4o-openai"])
    def test_a_maker_word_of_the_same_maker_is_not_ambiguous(self, name: str) -> None:
        assert model_family(name) in KNOWN_FAMILIES

    @pytest.mark.parametrize("name", ["qwen3-alibabax", "qwen3-metal", "qwen3-ibmx", "qwen3-googles", "qwen3-xmeta"])
    def test_a_letter_next_to_the_word_is_not_a_mention(self, name: str) -> None:
        assert model_family(name) == "alibaba"

    @pytest.mark.parametrize("name", ["qwen3-google2-x", "qwen3-meta3", "qwen3-ibm7b"])
    def test_a_digit_after_the_word_still_counts_as_a_mention(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES

    @pytest.mark.parametrize("name", ["command-z", "command-b", "command-ar", "command-rx"])
    def test_only_command_r_and_command_a_are_cohere(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES

    @pytest.mark.parametrize("name", ["command-r", "command-a", "command-r7b", "command-a-03-2025"])
    def test_command_r_and_command_a_are_cohere(self, name: str) -> None:
        assert model_family(name) == "cohere"

    @pytest.mark.parametrize("name", ["meta-foo", "google-tune", "ibm-model", "openai-compatible-x", "cohere-x", "ai2x"])
    def test_a_maker_word_as_the_first_token_still_does_not_place_the_name(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES


class TestOpenAIMentionsInsideNames:
    """``chatgpt``, ``gpt`` and glued ``gpt4`` / ``gpt4o`` / ``gpt35`` count as a second maker anywhere in a name."""

    @pytest.mark.parametrize(
        "name",
        [
            "llama-3-8b-chatgpt-distill",
            "qwen3-gpt-distilled",
            "mistral-7b-gpt4-distill",
            "qwen2.5-7b-gpt4o-distill",
            "gemma3-gpt35-sft",
            "deepseek-r1:7b-gpt4",
            "llama-3-chatgpt4-x",
            "qwen3 gpt-4o lora",
            "mistral-7b-gpt-j-merge",
        ],
    )
    def test_an_openai_mention_makes_a_name_ambiguous(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent(name, "gpt-4o")
        with pytest.raises(UnknownFamilyError, match="openai"):
            assert_independent(name, "claude-opus")

    @pytest.mark.parametrize("name", ["qwen3-gptq", "qwen3-gpt4all", "qwen3-GPTQ-Int4", "llama-3-gptj", "qwen3-gpt2x"])
    def test_a_word_that_only_starts_with_gpt_is_not_a_mention(self, name: str) -> None:
        assert model_family(name) in KNOWN_FAMILIES

    @pytest.mark.parametrize("name", ["gpt-4o-chatgpt-x", "chatgpt-4o-latest", "gpt-4-turbo", "o3-mini-gpt4"])
    def test_openai_twice_in_one_name_is_not_ambiguous(self, name: str) -> None:
        assert model_family(name) == "openai"

    @pytest.mark.parametrize("name", ["gpt4-x-alpaca", "gpt-j-6b", "gpt2", "gpt4all-j", "gpt-neox-20b"])
    def test_a_leading_gpt_word_still_does_not_place_the_name(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES


class TestCamelCaseGlue:
    """Lowercasing glues ``DistillQwen``; a second scan splits camel case so the glued maker is still seen."""

    @pytest.mark.parametrize(
        "name",
        [
            "deepseek-r1-DistillQwen-7B",
            "DeepSeek-R1-DistilQwen2.5-7B",
            "deepseek-r1:7b-DistillQwen",
            "Org/DeepSeek-R1-DistillLlama-8B",
        ],
    )
    def test_a_camel_case_glued_maker_is_seen(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent(name, "qwen2.5:7b")

    @pytest.mark.parametrize(
        "name",
        [
            "Qwen2.5-Coder-7B-Instruct",
            "Llama-3.1-8B-Instruct",
            "Meta-Llama-3-8B-Instruct",
            "Qwen3-Next-80B-A3B-Instruct",
            "Phi-3.5-mini-instruct",
            "Mistral-7B-Instruct-v0.3-GGUF",
            "Qwen2.5-7B-Instruct-GPTQ-Int4",
        ],
    )
    def test_camel_case_inside_one_makers_name_is_not_ambiguous(self, name: str) -> None:
        assert model_family(name) in KNOWN_FAMILIES

    def test_the_lowercase_spelling_stays_one_word(self) -> None:
        """Documented: without a case boundary there is nothing to split, so the glued word is not seen."""
        assert model_family("deepseek-distillqwen-7b") == "deepseek"


class TestInvisibleAndCompatibilityCharacters:
    """NFKC and removal of format/combining characters happen before the scan."""

    @staticmethod
    def _variants() -> list[str]:
        zero_width = chr(0x200B)
        soft_hyphen = chr(0x00AD)
        bidi = chr(0x200E)
        combining = chr(0x0308)
        fullwidth = "".join(chr(ord(c) - 0x21 + 0xFF01) for c in "qwen")
        math_bold = "".join(chr(0x1D41A + ord(c) - ord("a")) for c in "qwen")
        return [
            "qw" + zero_width + "en",
            "q" + soft_hyphen + "wen",
            "qwe" + bidi + "n",
            "qwen" + combining,
            "q" + combining + "wen",  # no precomposed letter exists, so the mark is dropped, not composed
            fullwidth,
            math_bold,
        ]

    def test_each_variant_of_a_second_maker_is_seen(self) -> None:
        for variant in self._variants():
            name = f"deepseek-r1-distill-{variant}-7b"
            assert model_family(name) not in KNOWN_FAMILIES, ascii(variant)
            with pytest.raises(UnknownFamilyError, match="more than one maker"):
                assert_independent(name, "qwen2.5:7b")

    def test_each_variant_of_the_leading_maker_is_placed(self) -> None:
        for variant in self._variants():
            assert model_family(variant + "3:8b") == "alibaba", ascii(variant)

    def test_a_zero_width_character_is_read_both_ways(self) -> None:
        """Deleted (``qw`` + it + ``en`` is ``qwen``) and as a separator (``deepseek`` + it + ``qwen3`` is two words)."""
        name = "deepseek" + chr(0x200B) + "qwen3"
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="deepseek and alibaba"):
            assert_independent(name, "claude-opus")

    def test_nfkc_changes_a_lineage_key_and_a_lookup_alike(self) -> None:
        fullwidth_tune = "".join(chr(ord(c) - 0x21 + 0xFF01) for c in "acme-tune")
        assert model_family("acme-tune", lineage={fullwidth_tune: "qwen3"}) == "alibaba"

    def test_look_alike_letters_from_another_script_are_not_handled(self) -> None:
        """Documented limit: a Cyrillic letter for a Latin one is neither normalized nor refused."""
        cyrillic_e = chr(0x0435)
        name = f"deepseek-r1-distill-qw{cyrillic_e}n-7b"
        assert model_family(name) == "deepseek"
        assert_independent(name, "qwen2.5:7b")  # passes: the look-alike hides the second maker


class TestAliasesThatHideTheirLineage:
    """Documented limits: the alias says one maker, the model is another maker's."""

    def test_the_nemotron_70b_alias_is_a_llama_fine_tune_labelled_nvidia(self) -> None:
        assert model_family("nemotron:70b") == "nvidia"
        assert_independent("nemotron:70b", "llama3.1:70b")  # passes: nothing in the text says Llama

    def test_declaring_the_lineage_fixes_it(self) -> None:
        lineage = {"nemotron": "meta"}
        assert model_family("nemotron:70b", lineage=lineage) == "meta"
        with pytest.raises(SameFamilyError):
            assert_independent("nemotron:70b", "llama3.1:70b", lineage=lineage)
        assert_independent("nemotron:70b", "gemma3:27b", lineage=lineage)

    def test_the_lineage_key_covers_the_alias_only_not_the_other_nemotron_names(self) -> None:
        lineage = {"nemotron": "meta"}
        assert model_family("nemotron-mini:4b", lineage=lineage) == "nvidia"
        assert model_family("nemotron-3-nano:30b", lineage=lineage) == "nvidia"
        assert model_family("nvidia-nemotron-3-nano", lineage=lineage) == "nvidia"


class TestOpenAIRange:
    @pytest.mark.parametrize("name", ["o10", "o11-mini", "o99", "o99-pro", "chatgpt", "ChatGPT"])
    def test_two_digit_o_series_and_bare_chatgpt(self, name: str) -> None:
        assert model_family(name) == "openai"

    @pytest.mark.parametrize("name", ["o100", "o0", "o00", "o1a", "chatgptx"])
    def test_outside_the_range_is_unknown(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES


class TestLineage:
    def test_declared_fine_tune_resolves_to_its_base(self) -> None:
        lineage = {"acme-support-7b-v9": "Qwen/Qwen2.5-7B-Instruct"}
        assert resolve_base_model("acme-support-7b-v9", lineage=lineage) == "Qwen/Qwen2.5-7B-Instruct"
        assert model_family("acme-support-7b-v9:latest", lineage=lineage) == "alibaba"

    def test_declared_lineage_makes_the_pair_same_family(self) -> None:
        lineage = {"acme-support-7b-v9": "Qwen/Qwen2.5-7B-Instruct"}
        with pytest.raises(SameFamilyError, match="shares the proposer family"):
            assert_independent("acme-support-7b-v9", "qwen2.5:14b", lineage=lineage)

    def test_declared_lineage_makes_an_unknown_name_verifiable(self) -> None:
        lineage = {"acme-support-7b-v9": "Qwen/Qwen2.5-7B-Instruct"}
        assert_independent("acme-support-7b-v9", "gpt-oss:20b", lineage=lineage)

    def test_without_lineage_the_same_name_fails_closed(self) -> None:
        with pytest.raises(UnknownFamilyError):
            assert_independent("acme-support-7b-v9", "gpt-oss:20b")

    def test_tag_suffix_is_ignored_in_keys_and_lookups(self) -> None:
        assert model_family("tune:v3", lineage={"TUNE:v1": "gemma3"}) == "google"

    def test_key_without_org_matches_a_name_with_org(self) -> None:
        assert model_family("someorg/tune", lineage={"tune": "llama3"}) == "meta"

    def test_key_with_org_matches_only_that_org(self) -> None:
        lineage = {"orga/tune": "llama3"}
        assert model_family("orga/tune", lineage=lineage) == "meta"
        assert model_family("orgb/tune", lineage=lineage) == "tune"

    def test_base_may_be_a_family_label(self) -> None:
        assert model_family("tune", lineage={"tune": "qwen"}) == "alibaba"
        assert model_family("tune", lineage={"tune": "alibaba"}) == "alibaba"

    def test_chain_of_fine_tunes_is_followed(self) -> None:
        lineage = {"tune-b": "tune-a", "tune-a": "gemma3:27b"}
        assert model_family("tune-b", lineage=lineage) == "google"

    def test_declared_base_wins_over_the_name_table(self) -> None:
        """A tag that merely looks like one family but is declared from another resolves by the declaration."""
        assert model_family("llama-style-tune", lineage={"llama-style-tune": "gemma3"}) == "google"

    def test_declared_base_with_unknown_family_stays_unknown(self) -> None:
        lineage = {"tune": "some-private-base"}
        assert model_family("tune", lineage=lineage) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError):
            assert_independent("tune", "gemma3:27b", lineage=lineage)

    def test_lineage_loop_is_an_error_not_a_guess(self) -> None:
        with pytest.raises(ValueError, match="loops back"):
            model_family("a", lineage={"a": "b", "b": "a"})
        with pytest.raises(ValueError, match="loops back"):
            assert_independent("a", "gemma3:27b", lineage={"a": "a"})

    def test_overlong_chain_is_an_error(self) -> None:
        lineage = {f"t{i}": f"t{i + 1}" for i in range(20)}
        with pytest.raises(ValueError, match="hops"):
            model_family("t0", lineage=lineage)

    @staticmethod
    def _chain(hops: int) -> dict[str, str]:
        """``hops`` declared entries: t0 -> t1 -> ... -> gemma3."""
        lineage = {f"t{i}": f"t{i + 1}" for i in range(hops - 1)}
        lineage[f"t{hops - 1}"] = "gemma3"
        return lineage

    def test_eight_declared_hops_resolve_and_nine_do_not(self) -> None:
        assert model_family("t0", lineage=self._chain(1)) == "google"
        assert model_family("t0", lineage=self._chain(8)) == "google"
        with pytest.raises(ValueError, match="longer than 8 hops"):
            model_family("t0", lineage=self._chain(9))

    def test_the_full_tag_is_tried_before_the_bare_name(self) -> None:
        lineage = {"orga/tune": "llama3", "tune": "gemma3"}
        assert model_family("orga/tune", lineage=lineage) == "meta"  # the full key wins
        assert model_family("orgb/tune", lineage=lineage) == "google"  # no full key: the bare name
        assert resolve_base_model("orga/tune", lineage=lineage) == "llama3"

    def test_a_registry_entry_for_the_full_key_beats_a_per_call_bare_name(self) -> None:
        register_lineage({"orga/tune": "llama3"})
        assert model_family("orga/tune", lineage={"tune": "gemma3"}) == "meta"
        assert model_family("tune", lineage={"tune": "gemma3"}) == "google"

    def test_a_declared_base_is_stripped(self) -> None:
        assert resolve_base_model("tune", lineage={"tune": "  gemma3  "}) == "gemma3"
        assert model_family("tune", lineage={"tune": "  qwen  "}) == "alibaba"

    @pytest.mark.parametrize("key", ["", "   ", ":tag", " :tag"])
    def test_a_blank_lineage_key_is_rejected(self, key: str) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            model_family("x", lineage={key: "qwen"})
        with pytest.raises(ValueError, match="non-empty"):
            register_lineage({key: "qwen"})

    def test_lineage_errors_are_value_errors_not_independence_errors(self) -> None:
        with pytest.raises(ValueError) as info:
            assert_independent("a", "gemma3:27b", lineage={"a": "a"})
        assert not isinstance(info.value, FamilyIndependenceError)

    def test_bad_lineage_values_rejected(self) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            model_family("x", lineage={"x": ""})
        with pytest.raises(ValueError, match="non-empty"):
            model_family("x", lineage={"x": None})  # type: ignore[dict-item]
        with pytest.raises(TypeError, match="mapping"):
            model_family("x", lineage=["x"])  # type: ignore[arg-type]

    def test_resolve_base_model_returns_none_when_nothing_declared(self) -> None:
        assert resolve_base_model("tune") is None
        assert resolve_base_model("qwen3:8b") is None  # a known name is not a declared fine-tune


class TestRegistry:
    def test_registered_lineage_applies_to_every_call(self) -> None:
        register_lineage({"acme-tune": "gemma3:27b"})
        assert model_family("acme-tune") == "google"
        assert_independent("acme-tune", "qwen3:8b")
        assert resolve_base_model("acme-tune") == "gemma3:27b"

    def test_a_later_registration_replaces_an_earlier_one_for_the_same_key(self) -> None:
        register_lineage({"acme-tune": "gemma3"})
        register_lineage({"acme-tune": "qwen3"})
        assert model_family("acme-tune") == "alibaba"

    def test_registrations_accumulate(self) -> None:
        register_lineage({"tune-a": "gemma3"})
        register_lineage({"tune-b": "qwen3"})
        assert model_family("tune-a") == "google"
        assert model_family("tune-b") == "alibaba"

    def test_per_call_lineage_overrides_the_registry(self) -> None:
        register_lineage({"acme-tune": "gemma3:27b"})
        assert model_family("acme-tune", lineage={"acme-tune": "llama3"}) == "meta"
        assert model_family("acme-tune") == "google"  # the registry itself is unchanged

    def test_clear_forgets_registrations(self) -> None:
        register_lineage({"acme-tune": "gemma3:27b"})
        clear_registered_lineage()
        with pytest.raises(UnknownFamilyError):
            assert_independent("acme-tune", "qwen3:8b")

    def test_bad_entry_leaves_the_registry_unchanged(self) -> None:
        register_lineage({"good": "gemma3"})
        with pytest.raises(ValueError):
            register_lineage({"also-good": "qwen3", "bad": ""})
        assert model_family("good") == "google"
        assert model_family("also-good") == "also-good"

    def test_registry_is_not_stored_by_reference(self) -> None:
        source = {"acme-tune": "gemma3"}
        register_lineage(source)
        source["acme-tune"] = "qwen3"
        assert model_family("acme-tune") == "google"


class TestDocumentedLimits:
    """Behaviour the README states as a limit, pinned so it cannot change silently."""

    def test_a_declaration_is_trusted_even_when_wrong(self) -> None:
        assert model_family("qwen3:8b", lineage={"qwen3": "gemma3"}) == "google"

    def test_a_distill_whose_name_hides_a_lineage_is_placed_by_its_name(self) -> None:
        """The check catches names that SAY both lineages; it cannot see one that is not in the name."""
        assert model_family("acme-reasoner-7b-distilled") not in KNOWN_FAMILIES  # unknown, not guessed
        assert model_family("deepseek-reasoner-7b") == "deepseek"  # a name with one lineage is taken at its word

    def test_provider_qualified_ids_are_not_parsed(self) -> None:
        assert model_family("anthropic.claude-3-5-sonnet-20240620-v1:0") not in KNOWN_FAMILIES


# The tests below pin the 0.1.1 fixes. Every non-ASCII character is built with chr(), so
# this file stays ASCII and each character is named where it is used.
TRADEMARK = chr(0x2122)
SERVICE_MARK = chr(0x2120)
NUMERO = chr(0x2116)
CELSIUS = chr(0x2103)
REGISTERED = chr(0x00AE)
DOTTED_CAPITAL_I = chr(0x0130)
ZERO_WIDTH_SPACE = chr(0x200B)
ENCLOSING_CIRCLE = chr(0x20DD)
COMBINING_DIAERESIS = chr(0x0308)


def _circled(word: str) -> str:
    """``word`` (lowercase ASCII) in circled small letters, which NFKC maps back to single letters."""
    return "".join(chr(0x24D0 + ord(c) - ord("a")) for c in word)


class TestSymbolsAreSeparators:
    """A symbol that NFKC spells out as several characters (a trademark sign) is typography, not part of the name."""

    @pytest.mark.parametrize(
        ("name", "family"),
        [
            (f"Llama{TRADEMARK} 3.1", "meta"),
            (f"Gemma{TRADEMARK} 3", "google"),
            (f"Claude{TRADEMARK} Opus", "anthropic"),
            (f"Qwen{TRADEMARK}-7B", "alibaba"),
            (f"Llama{SERVICE_MARK} 3", "meta"),
            (f"Qwen{NUMERO}", "alibaba"),
            (f"Gemini{CELSIUS}", "google"),
            (f"Gemma{REGISTERED} 3", "google"),
            (f"{TRADEMARK}Llama", "meta"),
            (f"Llama{TRADEMARK}", "meta"),
        ],
    )
    def test_the_maker_is_placed_through_the_sign(self, name: str, family: str) -> None:
        assert model_family(name) == family
        assert_independent(name, "gpt-4o")
        assert_independent("gpt-4o", name)

    def test_a_sign_does_not_hide_a_second_maker(self) -> None:
        for name, makers in [
            (f"deepseek-r1-distill-Qwen{TRADEMARK}-7b", "deepseek and alibaba"),
            (f"llama3-Gemini{TRADEMARK}", "meta and google"),
            (f"Qwen3{SERVICE_MARK}-Llama{TRADEMARK}-merge", "alibaba and meta"),
        ]:
            with pytest.raises(UnknownFamilyError, match=makers):
                assert_independent(name, "claude-opus")

    def test_a_sign_between_two_words_separates_them(self) -> None:
        """``llama3`` + sign + ``qwen3``: NFKC alone would glue them into ``llama3tmqwen3``."""
        with pytest.raises(UnknownFamilyError, match="meta and alibaba"):
            assert_independent(f"llama3{TRADEMARK}qwen3", "claude-opus")

    def test_a_symbol_that_nfkc_turns_into_one_letter_is_still_that_letter(self) -> None:
        circled = _circled("qwen")
        assert model_family(f"{circled}3:8b") == "alibaba"
        with pytest.raises(UnknownFamilyError, match="deepseek and alibaba"):
            assert_independent(f"deepseek-{circled}3", "claude-opus")


class TestDottedCapitalI:
    """A dotted capital I lowercases to ``i`` plus a combining mark; the mark must not survive."""

    def test_a_name_with_dotted_capitals_is_placed(self) -> None:
        assert model_family(f"GEM{DOTTED_CAPITAL_I}N{DOTTED_CAPITAL_I}-2.5-pro") == "google"
        assert model_family(f"M{DOTTED_CAPITAL_I}STRAL:7b") == "mistral"
        assert model_family(f"M{DOTTED_CAPITAL_I}STRAL:7b") == model_family("MISTRAL:7b")

    @pytest.mark.parametrize(
        ("name", "makers"),
        [
            (f"qwen3-GEM{DOTTED_CAPITAL_I}N{DOTTED_CAPITAL_I}-distill", "alibaba and google"),
            (f"qwen3-M{DOTTED_CAPITAL_I}STRAL-tune", "alibaba and mistral"),
            (f"llama3-ANTHROP{DOTTED_CAPITAL_I}C-tune", "meta and anthropic"),
        ],
    )
    def test_a_second_maker_spelled_with_dotted_capitals_is_seen(self, name: str, makers: str) -> None:
        with pytest.raises(UnknownFamilyError, match=makers):
            assert_independent(name, "claude-opus")

    def test_a_lineage_key_is_folded_the_same_way(self) -> None:
        lineage = {f"M{DOTTED_CAPITAL_I}stral-tune": "gemma3"}
        assert model_family("mistral-tune", lineage=lineage) == "google"


class TestInvisibleCharactersAsTheOnlySeparator:
    """An invisible (Cf) character is read as a separator and also deleted; a maker either reading finds counts."""

    @staticmethod
    def _format_characters() -> list[str]:
        found = [chr(i) for i in range(sys.maxunicode + 1) if unicodedata.category(chr(i)) == "Cf"]
        assert len(found) > 100  # the zero-width, soft-hyphen, bidi, word-joiner, BOM and tag characters, and more
        return found

    @pytest.mark.parametrize("code", [0x200B, 0x00AD, 0x2060, 0xFEFF, 0x2063, 0x200E, 0x200D])
    def test_the_reported_names_are_refused(self, code: int) -> None:
        name = f"llama3{chr(code)}qwen3-x"
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="meta and alibaba"):
            assert_independent(name, "claude-opus")
        with pytest.raises(UnknownFamilyError, match="meta and alibaba"):
            assert_independent("claude-opus", name)

    def test_every_format_character_exposes_the_second_maker(self) -> None:
        for char in self._format_characters():
            for name, makers in [
                (f"llama3{char}qwen3-x", "meta and alibaba"),
                (f"gemma3{char}gpt-4o", "google and openai"),
                (f"deepseek-r1-distill{char}qwen-7b", "deepseek and alibaba"),
            ]:
                with pytest.raises(UnknownFamilyError, match=makers):
                    assert_independent(name, "claude-opus")

    def test_every_format_character_inside_a_word_still_hides_nothing(self) -> None:
        for char in self._format_characters():
            assert model_family(f"qw{char}en3:8b") == "alibaba", ascii(char)
            with pytest.raises(UnknownFamilyError, match="deepseek and alibaba"):
                assert_independent(f"deepseek-r1-distill-qw{char}en-7b", "claude-opus")

    def test_a_format_character_inside_one_makers_name_is_not_a_second_maker(self) -> None:
        for char in self._format_characters():
            assert model_family(f"qwen3{char}qwq") == "alibaba", ascii(char)
            assert model_family(f"Qwen2.5{char}-7B-Instruct") == "alibaba", ascii(char)

    def test_the_second_reading_never_places_a_name(self) -> None:
        """``llama`` + invisible + ``x`` stays unknown: placing a name needs the deleted reading to say so."""
        assert model_family(f"llama{ZERO_WIDTH_SPACE}x") not in KNOWN_FAMILIES


class TestCamelCaseMakerWords:
    """A maker word that has a capital inside it (``DeepSeek``, ``QwQ``) is still seen when glued to a capital."""

    @pytest.mark.parametrize(
        "word",
        ["DeepSeekV3.1", "DeepSeekV3", "DeepSeekR1", "DeepSeekCoder", "DeepSeekMath", "DeepSeekChat", "DeepSeekOCR"],
    )
    @pytest.mark.parametrize("leading", ["Qwen3-8B", "Llama-3.1-8B", "gemma-3-12b", "Mistral-7B", "claude-opus"])
    def test_a_glued_deepseek_is_a_second_maker(self, leading: str, word: str) -> None:
        name = f"{leading}-{word}-Distill"
        assert model_family(name) not in KNOWN_FAMILIES
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent(name, "gpt-4o")

    def test_the_reported_name_is_refused(self) -> None:
        with pytest.raises(UnknownFamilyError, match="alibaba and deepseek"):
            assert_independent("Qwen3-8B-DeepSeekV3.1-Distill", "claude-opus")

    @pytest.mark.parametrize(
        ("word", "makers"),
        [
            ("QwQ32B", "meta and alibaba"),
            ("QwQ", "meta and alibaba"),
            ("ChatGLM4", "meta and zhipu"),
            ("GptOss", "meta and openai"),
            ("PaliGemma", "meta and google"),
            ("EmbeddingGemma", "meta and google"),
            ("DeepSeekV3", "meta and deepseek"),
            ("CommandR", "meta and cohere"),
        ],
    )
    def test_a_maker_word_with_a_capital_inside_it_is_seen(self, word: str, makers: str) -> None:
        with pytest.raises(UnknownFamilyError, match=makers):
            assert_independent(f"llama3-Distill{word}", "claude-opus")

    def test_a_word_that_ends_at_a_boundary_is_still_a_mention(self) -> None:
        with pytest.raises(UnknownFamilyError, match="meta and deepseek"):
            assert_independent("llama3-DistillDeepSeek-7B", "claude-opus")

    def test_deepseek_alone_is_unchanged(self) -> None:
        assert model_family("DeepSeek-V3") == "deepseek"
        assert model_family("DeepSeek-R1-Distill-Llama-8B") not in KNOWN_FAMILIES  # two makers, as before
        assert model_family("DeepSeekV3") not in KNOWN_FAMILIES  # glued to a capital it is not placed, as documented

    def test_the_lowercase_glue_stays_unseen(self) -> None:
        """Documented: with no capital there is no boundary to read."""
        assert model_family("llama3-deepseekv3") == "meta"

    def test_a_camel_scan_over_a_long_name_stays_fast(self) -> None:
        name = ("DeepSeekV3" * 52)[:512]
        assert model_family(name) not in KNOWN_FAMILIES


class TestCamelBoundaryMutationGaps:
    """Each case fails if one part of the camel-case rule or of the cleaning is removed."""

    def test_an_enclosing_mark_is_removed_like_a_combining_mark(self) -> None:
        name = f"llama3-qw{ENCLOSING_CIRCLE}en3"
        assert unicodedata.category(ENCLOSING_CIRCLE) == "Me"
        with pytest.raises(UnknownFamilyError, match="meta and alibaba"):
            assert_independent(name, "claude-opus")

    @pytest.mark.parametrize("name", ["llama3-R1Qwen3", "llama3-X9Qwen", "llama3-7bQwen"])
    def test_a_boundary_after_a_digit_splits(self, name: str) -> None:
        with pytest.raises(UnknownFamilyError, match="meta and alibaba"):
            assert_independent(name, "claude-opus")

    @pytest.mark.parametrize("name", ["llama3-DistillQWEN", "llama3-R1QWEN-7B", "llama3-DistillQWQ"])
    def test_a_boundary_before_an_all_capitals_word_splits(self, name: str) -> None:
        with pytest.raises(UnknownFamilyError, match="meta and alibaba"):
            assert_independent(name, "claude-opus")

    def test_the_camel_scan_reads_the_cleaned_name(self) -> None:
        """A combining mark between ``Distill`` and ``Qwen`` would hide the boundary if the scan read the raw name."""
        name = f"llama3-Distill{COMBINING_DIAERESIS}Qwen"
        with pytest.raises(UnknownFamilyError, match="meta and alibaba"):
            assert_independent(name, "claude-opus")

    def test_a_boundary_needs_a_lowercase_letter_or_digit_before_it(self) -> None:
        """An all-capitals run has no inner boundary, so a glued all-capitals maker is not seen (documented)."""
        assert model_family("llama3-DISTILLQWEN") == "meta"
        assert model_family("llama3-DISTILL-QWEN") not in KNOWN_FAMILIES  # a hyphen separates them


class TestOpenAIPatternsHaveNoRedundantParts:
    """The old and the simplified OpenAI patterns accept exactly the same strings."""

    # 0.1.0 patterns, kept here verbatim; the optional hyphen and the dotted-number group changed nothing.
    OLD_LEADING = r"(?:chat)?gpt-[0-9]+(?:\.[0-9]+)*o?(?![^\W_])"
    OLD_MENTION = r"gpt-?[0-9]+(?:\.[0-9]+)*o?(?![^\W_])"

    @staticmethod
    def _inputs() -> Iterator[str]:
        alphabet = ["-", ".", "4", "1", "o", "x", "_", " ", chr(0x00E9)]
        for prefix in ("gpt", "chatgpt"):
            yield prefix
            for length in range(1, 6):
                for suffix in itertools.product(alphabet, repeat=length):
                    yield prefix + "".join(suffix)

    def test_the_leading_pattern_is_equivalent_to_the_old_one(self) -> None:
        new_patterns = [pattern for pattern, _ in family_module._EXACT_PATTERNS if pattern.startswith("(?:chat)?gpt-")]
        assert new_patterns == [r"(?:chat)?gpt-[0-9]+o?(?![^\W_])"]
        old, new = re.compile(self.OLD_LEADING), re.compile(new_patterns[0])
        for text in self._inputs():
            assert bool(old.match(text)) == bool(new.match(text)), repr(text)

    def test_the_mention_patterns_accept_the_same_strings_as_the_old_ones(self) -> None:
        openai = [pattern for pattern, maker in family_module._MENTION_PATTERNS if maker == "openai"]
        assert len(openai) == 4  # chatgpt, gpt followed by a number, a bare gpt, the label
        old = [
            re.compile(p)
            for p in (r"chatgpt(?![^\W\d_])", self.OLD_MENTION, r"gpt(?![^\W_])", r"openai(?![^\W\d_])")
        ]
        for text in self._inputs():
            assert any(p.match(text) for p in old) == any(p.match(text) for p in openai), repr(text)

    @pytest.mark.parametrize(
        "name", ["gpt-4", "gpt-4o", "gpt-4.1", "gpt-4.1-mini", "gpt-5.2", "gpt4", "gpt4o", "gpt35", "gpt-4chan", "gpt4.1x"]
    )
    def test_the_documented_forms_behave_as_before(self, name: str) -> None:
        with pytest.raises(UnknownFamilyError, match="meta and openai"):
            assert_independent(f"llama3-{name}-merge", "claude-opus")


class TestLineageKeyCollisions:
    """Two keys that read as the same model once cleaned are refused, not silently merged."""

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            (f"tune{ZERO_WIDTH_SPACE}-a", "tune-a"),
            ("Tune", "tune:v2"),
            (f"q{COMBINING_DIAERESIS}", "q"),
            (f"M{DOTTED_CAPITAL_I}stral-tune", "mistral-tune"),
            ("org/Tune", "org/tune:7b"),
        ],
    )
    def test_colliding_keys_are_refused(self, first: str, second: str) -> None:
        lineage = {first: "gemma3", second: "qwen3"}
        with pytest.raises(ValueError, match="name the same model"):
            model_family("x", lineage=lineage)
        with pytest.raises(ValueError, match="name the same model"):
            assert_independent("x", "gpt-4o", lineage=lineage)
        with pytest.raises(ValueError, match="name the same model"):
            register_lineage(lineage)
        assert resolve_base_model("tune-a") is None  # nothing was stored

    def test_a_collision_is_refused_even_when_both_bases_agree(self) -> None:
        with pytest.raises(ValueError, match="name the same model"):
            register_lineage({"Tune": "gemma3", "tune:v2": "gemma3"})

    def test_distinct_keys_are_accepted(self) -> None:
        register_lineage({"tune-a": "gemma3", "tune-b": "qwen3", "org/tune-a": "llama3"})
        assert model_family("tune-a") == "google"
        assert model_family("tune-b") == "alibaba"
        assert model_family("org/tune-a") == "meta"

    def test_the_registry_and_a_per_call_mapping_may_name_the_same_model(self) -> None:
        """Documented: a per-call entry replaces the registry's. That is not a collision inside one mapping."""
        register_lineage({"tune": "gemma3"})
        assert model_family("tune", lineage={"Tune": "qwen3"}) == "alibaba"


class TestNameLengthCap:
    """A model name, a lineage key and a lineage base are refused above 512 characters."""

    def test_a_name_at_the_cap_is_read(self) -> None:
        name = "a" * 512
        assert model_family(name) == name
        with pytest.raises(UnknownFamilyError):
            assert_independent(name, "gpt-4o")

    def test_a_name_over_the_cap_is_refused_with_a_clear_error(self) -> None:
        with pytest.raises(ValueError, match="513 characters long; names longer than 512 are refused"):
            model_family("a" * 513)
        with pytest.raises(ValueError, match="longer than 512"):
            assert_independent("qwen3:8b", "gemma3" + "x" * 600)
        with pytest.raises(ValueError, match="longer than 512"):
            assert_independent("q" * 513, "gemma3")
        with pytest.raises(ValueError, match="longer than 512"):
            resolve_base_model("a" * 513)

    def test_the_error_is_a_value_error_not_an_independence_error(self) -> None:
        with pytest.raises(ValueError) as info:
            model_family("a" * 513)
        assert not isinstance(info.value, FamilyIndependenceError)

    def test_a_long_name_never_resolves_to_a_family_by_truncation(self) -> None:
        """The first 512 characters are a clean ``qwen3``; the rest is a second maker. It must not pass."""
        with pytest.raises(ValueError):
            assert_independent("qwen3-" + "x" * 600 + "-deepseek", "claude-opus")

    def test_a_lineage_key_or_base_over_the_cap_is_refused(self) -> None:
        with pytest.raises(ValueError, match="longer than 512"):
            register_lineage({"k" * 513: "gemma3"})
        with pytest.raises(ValueError, match="longer than 512"):
            register_lineage({"tune": "gemma3-" + "b" * 600})
        assert resolve_base_model("tune") is None

    def test_the_cap_counts_the_characters_given_not_what_normalization_makes_of_them(self) -> None:
        expanding = chr(0xFDFA)  # NFKC spells it out as eighteen characters
        assert len(unicodedata.normalize("NFKC", expanding)) > 10
        assert model_family(expanding * 100) not in KNOWN_FAMILIES  # 100 characters in, thousands after NFKC: read

    def test_a_non_string_is_still_a_type_error(self) -> None:
        with pytest.raises(TypeError, match="model name must be a string"):
            model_family(7)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="model name must be a string"):
            assert_independent("qwen3", None)  # type: ignore[arg-type]


class TestTableNamesAddedIn011:
    """Names added to the table in 0.1.1, each confirmed on its maker's own page (see the README)."""

    @pytest.mark.parametrize(
        ("name", "family"),
        [
            ("gpt-image-1", "openai"),
            ("gpt-image-1.5", "openai"),
            ("gpt-realtime", "openai"),
            ("gpt-realtime-2025-08-28", "openai"),
            ("codex-mini-latest", "openai"),
            ("text-embedding-3-large", "openai"),
            ("text-embedding-3-small", "openai"),
            ("whisper-1", "openai"),
            ("davinci-002", "openai"),
            ("babbage-002", "openai"),
            ("text-davinci-003", "openai"),
            ("codegemma", "google"),
            ("codegemma:7b", "google"),
            ("google/codegemma-7b", "google"),
            ("medgemma", "google"),
            ("MedGemma-27b-it", "google"),
            ("txgemma:9b", "google"),
            ("open-mistral-7b", "mistral"),
            ("open-mixtral-8x7b", "mistral"),
            ("open-mixtral-8x22b", "mistral"),
            ("open-mistral-nemo", "mistral"),
            ("open-mistral-nemo-2407", "mistral"),
            ("open-codestral-mamba", "mistral"),
            ("mathstral", "mistral"),
            ("mathstral:7b", "mistral"),
            ("command", "cohere"),
            ("command:latest", "cohere"),
            ("command-light", "cohere"),
            ("command-nightly", "cohere"),
            ("command-light-nightly", "cohere"),
            ("CohereLabs/c4ai-command-a-03-2025", "cohere"),
            ("c4ai-command-a", "cohere"),
            ("moonshot-v1-8k", "moonshot"),
            ("moonshot-v1-128k-vision-preview", "moonshot"),
            ("moonshot-v1-auto", "moonshot"),
        ],
    )
    def test_the_name_is_placed(self, name: str, family: str) -> None:
        assert model_family(name) == family

    @pytest.mark.parametrize(
        "name",
        [
            "whisper-large-v3",  # only whisper-1 was confirmed
            "whisper",
            "davinci",
            "babbage",
            "text-embedding-ada-002",
            "text-davinci-002",
            "open-mistral",
            "open-mixtral-8x9b",
            "mamba-codestral-7b-v0.1",  # not on docs.mistral.ai/models
            "command-z",
            "command-line",
            "gpt-imagery",
            "gpt-realtimes",
        ],
    )
    def test_a_neighbouring_name_that_was_not_confirmed_is_still_unknown(self, name: str) -> None:
        assert model_family(name) not in KNOWN_FAMILIES

    def test_command_counts_only_as_a_whole_name(self) -> None:
        """``command`` is an ordinary word: in the middle of a name it must not read as a second maker."""
        assert model_family("qwen3-command") == "alibaba"
        assert model_family("qwen3-command-light") == "alibaba"
        assert model_family("command-line-helper") not in KNOWN_FAMILIES

    def test_the_new_names_take_part_in_the_second_maker_check(self) -> None:
        with pytest.raises(UnknownFamilyError, match="alibaba and mistral"):
            assert_independent("qwen3-open-mistral-7b-merge", "claude-opus")
        with pytest.raises(UnknownFamilyError, match="alibaba and openai"):
            assert_independent("qwen3-whisper-1-tune", "claude-opus")
        with pytest.raises(SameFamilyError):
            assert_independent("codegemma:7b", "gemini-2.5-pro")
        with pytest.raises(SameFamilyError):
            assert_independent("open-mixtral-8x7b", "mistral-large")
        assert_independent("moonshot-v1-8k", "claude-opus")


class TestCamelEdgeCases:
    """Edges of the camel-case rule, of the symbol rule and of the helper that cuts a name at the boundaries."""

    @pytest.mark.parametrize(
        ("name", "makers"),
        [
            ("llama3-DistillAnthropic", "meta and anthropic"),  # the capital is an A
            ("llama3-DistillZhipu", "meta and zhipu"),  # the capital is a Z
            ("llama3-DistillaQwen", "meta and alibaba"),  # the letter before it is an a
            ("llama3-DistillzQwen", "meta and alibaba"),  # ... a z
            ("llama3-V0Qwen", "meta and alibaba"),  # ... a 0
            ("llama3-V9Qwen", "meta and alibaba"),  # ... a 9
        ],
    )
    def test_the_boundary_holds_at_the_edge_letters_and_digits(self, name: str, makers: str) -> None:
        with pytest.raises(UnknownFamilyError, match=makers):
            assert_independent(name, "claude-opus")

    @pytest.mark.parametrize("name", ["llama3-VQwen", "llama3ZQwen", "llama3AQwen", "llama3-DISTILLQwen"])
    def test_a_capital_after_a_capital_does_not_start_a_word(self, name: str) -> None:
        """Documented: an upper-case run is one word, so the glued second maker is not seen."""
        assert model_family(name) in KNOWN_FAMILIES

    def test_a_hyphen_still_separates_a_capital(self) -> None:
        assert model_family("llama3-V-Qwen3") not in KNOWN_FAMILIES

    @pytest.mark.parametrize("code", [0x20A8, 0xFDFC])
    def test_the_currency_symbols_are_spelled_out_by_nfkc(self, code: int) -> None:
        char = chr(code)
        assert unicodedata.category(char) == "Sc"
        assert len(unicodedata.normalize("NFKC", char)) > 1

    @pytest.mark.parametrize(
        ("name", "family"),
        [
            (f"Llama{chr(0x20A8)}", "meta"),
            (f"Qwen{chr(0xFDFC)}", "alibaba"),
            (f"Gemma{chr(0x20A8)} 3", "google"),
            (f"Gemma{chr(0xFDFC)}3", "google"),
        ],
    )
    def test_a_currency_symbol_that_nfkc_spells_out_is_a_separator(self, name: str, family: str) -> None:
        assert model_family(name) == family

    @pytest.mark.parametrize("word", ["Chatgpt", "Acmegemma", "Google3", "Chatgpt4", "Openai2"])
    def test_a_glued_mention_only_word_is_a_second_maker(self, word: str) -> None:
        with pytest.raises(UnknownFamilyError, match="more than one maker"):
            assert_independent(f"llama3-Distill{word}", "claude-opus")

    @pytest.mark.parametrize("name", ["llama3-DistillOpenAI-7b", "llama3-DistillOpenAI3-7b", "llama3-R1OpenAI-x"])
    def test_a_glued_label_with_a_capital_inside_it_is_a_second_maker(self, name: str) -> None:
        """``OpenAI`` has a boundary inside it, so cutting at every boundary alone would split it into ``open-ai``."""
        with pytest.raises(UnknownFamilyError, match="meta and openai"):
            assert_independent(name, "claude-opus")

    def test_the_first_part_of_a_name_cut_at_its_boundaries_is_scanned(self) -> None:
        """``CommandR`` is only ``command-r`` once cut; the cut comes first in this name, so it is the first part."""
        with pytest.raises(UnknownFamilyError, match="cohere"):
            assert_independent("CommandR-Llama-3", "claude-opus")
        assert family_module._split_at("aBcD", [1, 3]) == ["a", "Bc", "D"]
        assert family_module._split_at("abc", []) == ["abc"]
        assert family_module._split_at("abc", [1]) == ["a", "bc"]

    def test_a_word_may_end_at_the_fourth_next_boundary_but_not_the_fifth(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """No real maker word has more than one boundary inside it; made-up words pin how far the scan reaches."""

        table = family_module._PATTERNS

        def teach(word: str) -> None:  # the table plus exactly one made-up word
            pattern = re.compile(word + r"(?![^\W\d_])")
            monkeypatch.setattr(family_module, "_PATTERNS", (*table, (pattern, "acme")))

        # Three boundaries inside the word (Bbb, Ccc, Ddd); the word ends at the fourth boundary (Eee).
        teach("aaabbbcccddd")
        assert "acme" in family_module._resolve("llama3-DistillAaaBbbCccDddEee", {})[1]
        # Four boundaries inside the word: it would have to end at the fifth boundary, beyond the reach of four.
        teach("aaabbbcccdddeee")
        assert "acme" not in family_module._resolve("llama3-DistillAaaBbbCccDddEeeFff", {})[1]
        # The same word written as a plain token needs no boundary at all.
        assert "acme" in family_module._resolve("llama3-aaabbbcccdddeee", {})[1]
