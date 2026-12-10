"""Tests for grounded_critic.critic.

No test opens a connection (the autouse fixture in conftest.py makes every
socket connect fail). ``urllib.request.urlopen`` is replaced by a fake that
records the request it was given, so the URL, the payload and the timeout can
be asserted.
"""

from __future__ import annotations

import io
import json
from typing import Any
import urllib.error
import urllib.request

import pytest

from grounded_critic import (
    DEFAULT_OLLAMA_URL,
    CallableCritic,
    Critic,
    CriticVerdict,
    OllamaCritic,
    build_prompt,
    parse_critic_response,
)


class FakeResponse:
    def __init__(self, body: bytes) -> None:
        self._body = body
        self.read_sizes: list[int | None] = []

    def read(self, amt: int | None = None) -> bytes:
        self.read_sizes.append(amt)
        return self._body if amt is None else self._body[:amt]

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None


class FakeUrlopen:
    """Stands in for urllib.request.urlopen; records every call."""

    def __init__(self, body: bytes | None = None, raises: BaseException | None = None) -> None:
        self.body = body
        self.raises = raises
        self.requests: list[urllib.request.Request] = []
        self.timeouts: list[float | None] = []
        self.responses: list[FakeResponse] = []

    def __call__(self, request: urllib.request.Request, timeout: float | None = None) -> FakeResponse:
        self.requests.append(request)
        self.timeouts.append(timeout)
        if self.raises is not None:
            raise self.raises
        assert self.body is not None
        response = FakeResponse(self.body)
        self.responses.append(response)
        return response


def _chat_body(content: str) -> bytes:
    return json.dumps({"message": {"role": "assistant", "content": content}}).encode("utf-8")


def _install(monkeypatch: pytest.MonkeyPatch, fake: FakeUrlopen) -> FakeUrlopen:
    monkeypatch.setattr(urllib.request, "urlopen", fake)
    return fake


class TestBuildPrompt:
    def test_no_trajectory_summary_omits_that_section(self) -> None:
        prompt = build_prompt("the draft", ["[block/x] c: m"], None)
        assert "TRAJECTORY SUMMARY" not in prompt
        assert "the draft" in prompt
        assert "- [block/x] c: m" in prompt

    def test_empty_trajectory_summary_is_omitted_too(self) -> None:
        assert "TRAJECTORY SUMMARY" not in build_prompt("draft", [], "")

    def test_trajectory_summary_included_verbatim(self) -> None:
        prompt = build_prompt("draft", [], "step 1 -> step 2 -> final answer")
        assert "TRAJECTORY SUMMARY (provided by the caller)" in prompt
        assert "step 1 -> step 2 -> final answer" in prompt
        assert "COMPACT" not in prompt  # the library does not claim the text is compact

    def test_a_long_trajectory_text_is_passed_through_unchecked(self) -> None:
        text = "step\n" * 5000
        assert text in build_prompt("draft", [], text)

    def test_no_signals_renders_none_placeholder(self) -> None:
        assert "- (none)" in build_prompt("draft", [], None)

    def test_braces_in_the_draft_and_signals_are_safe(self) -> None:
        prompt = build_prompt('{"a": {1}} {x}', ["[warn/s] c: {not a field}"], "{summary}")
        assert '{"a": {1}} {x}' in prompt
        assert "{not a field}" in prompt
        assert "{summary}" in prompt

    def test_prompt_is_generic_and_keeps_its_structure(self) -> None:
        prompt = build_prompt("draft", ["s"], None)
        assert "DRAFT:" in prompt
        assert "a DRAFT output" in prompt
        assert "facing" not in prompt
        assert "NOT your opinion" in prompt
        assert "rule-based checks" in prompt
        for decision in ('"accept"', '"revise"', '"reject"'):
            assert decision in prompt
        assert "ONLY a JSON object" in prompt


class TestParse:
    @pytest.mark.parametrize("decision", ["accept", "revise", "reject"])
    def test_valid_decision_roundtrips(self, decision: str) -> None:
        text = f'{{"decision": "{decision}", "reasons": ["r1", "r2"]}}'
        assert parse_critic_response(text) == CriticVerdict(decision=decision, reasons=("r1", "r2"), raw_response=text)

    def test_decision_is_case_and_whitespace_normalized(self) -> None:
        assert parse_critic_response('{"decision": " REJECT ", "reasons": []}').decision == "reject"

    def test_string_reason_wrapped_in_a_list(self) -> None:
        assert parse_critic_response('{"decision": "accept", "reasons": "single reason"}').reasons == ("single reason",)

    def test_missing_reasons_defaults_to_empty_tuple(self) -> None:
        assert parse_critic_response('{"decision": "accept"}').reasons == ()

    def test_null_reasons_defaults_to_empty_tuple(self) -> None:
        assert parse_critic_response('{"decision": "accept", "reasons": null}').reasons == ()

    @pytest.mark.parametrize(("raw", "expected"), [("5", ("5",)), ('{"k": "v"}', ("{'k': 'v'}",)), ("true", ("True",))])
    def test_non_list_non_string_reasons_do_not_crash(self, raw: str, expected: tuple[str, ...]) -> None:
        verdict = parse_critic_response(f'{{"decision": "accept", "reasons": {raw}}}')
        assert verdict.decision == "accept"
        assert verdict.reasons == expected

    def test_non_string_reason_items_are_stringified(self) -> None:
        assert parse_critic_response('{"decision": "accept", "reasons": [1, null]}').reasons == ("1", "None")

    def test_invalid_json_defaults_to_revise(self) -> None:
        verdict = parse_critic_response("not json at all")
        assert verdict.decision == "revise"
        assert "not valid JSON" in verdict.reasons[0]
        assert verdict.raw_response == "not json at all"

    def test_empty_string_defaults_to_revise(self) -> None:
        assert parse_critic_response("").decision == "revise"

    def test_fenced_json_is_not_unwrapped(self) -> None:
        verdict = parse_critic_response('```json\n{"decision": "accept"}\n```')
        assert verdict.decision == "revise"

    @pytest.mark.parametrize("text", ["[1, 2, 3]", '"accept"', "42", "null", "true"])
    def test_non_object_json_defaults_to_revise(self, text: str) -> None:
        verdict = parse_critic_response(text)
        assert verdict.decision == "revise"
        assert "not an object" in verdict.reasons[0]

    @pytest.mark.parametrize("text", ['{"decision": "maybe"}', '{"decision": ""}', "{}", '{"decision": null}'])
    def test_unrecognized_or_missing_decision_defaults_to_revise(self, text: str) -> None:
        verdict = parse_critic_response(text)
        assert verdict.decision == "revise"
        assert "unrecognized decision" in verdict.reasons[0]

    def test_decision_of_the_wrong_type_defaults_to_revise(self) -> None:
        assert parse_critic_response('{"decision": ["accept"]}').decision == "revise"

    def test_a_non_string_input_defaults_to_revise(self) -> None:
        verdict = parse_critic_response(None)
        assert verdict.decision == "revise"
        assert verdict.raw_response == "None"

    def test_deeply_nested_json_defaults_to_revise(self) -> None:
        verdict = parse_critic_response("[" * 100000)
        assert verdict.decision == "revise"

    def test_no_failure_path_returns_accept(self) -> None:
        for text in ["", "x", "[]", "{}", '{"decision": "yes"}', '{"decision": ["accept"]}', None, 7]:
            assert parse_critic_response(text).decision != "accept"


class TestOllamaCriticConstruction:
    def test_model_and_default_url(self) -> None:
        critic = OllamaCritic("gemma3:27b")
        assert critic.model == "gemma3:27b"
        assert DEFAULT_OLLAMA_URL == "http://localhost:11434"

    def test_payload_shape(self) -> None:
        critic = OllamaCritic("gemma3:27b", temperature=0.3)
        assert critic._payload("critique this") == {
            "model": "gemma3:27b",
            "messages": [{"role": "user", "content": "critique this"}],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.3},
        }

    @pytest.mark.parametrize(
        "url",
        [
            "file:///etc/hosts",
            "file://host/x",
            "ftp://example.com",
            "localhost:11434",
            "",
            "http://",
            "//host",
            None,
            5,
            ["http://localhost:11434"],
        ],
    )
    def test_non_http_base_url_rejected(self, url: Any) -> None:
        with pytest.raises(ValueError, match="base_url"):
            OllamaCritic("m", base_url=url)

    @pytest.mark.parametrize(
        "url",
        [
            "http://user:pw@localhost:11434",  # pragma: allowlist secret
            "http://user@localhost:11434",
            "http://@localhost:11434",
            "http://localhost:11434?x=1",
            "http://localhost:11434/?x=1",
            "http://localhost:11434/#frag",
            "http://localhost:11434#",
            "http://localhost:11434?",
        ],
    )
    def test_credentials_query_and_fragment_in_base_url_rejected(self, url: str) -> None:
        with pytest.raises(ValueError, match="credentials, a query or a fragment"):
            OllamaCritic("m", base_url=url)

    @pytest.mark.parametrize("temperature", [float("nan"), float("inf"), float("-inf"), "0.1", None, True, 2**2000])
    def test_non_finite_or_non_numeric_temperature_rejected(self, temperature: Any) -> None:
        with pytest.raises(ValueError, match="temperature"):
            OllamaCritic("m", temperature=temperature)

    @pytest.mark.parametrize("temperature", [0, 0.0, 0.7, 1, 2.0])
    def test_finite_temperature_accepted(self, temperature: float) -> None:
        OllamaCritic("m", temperature=temperature)

    @pytest.mark.parametrize("timeout", [float("inf"), 1e12, 86_401, "5", None, True])
    def test_unusable_timeout_rejected_at_construction(self, timeout: Any) -> None:
        with pytest.raises(ValueError, match="timeout_s"):
            OllamaCritic("m", timeout_s=timeout)

    def test_the_longest_accepted_timeout_is_one_day(self) -> None:
        OllamaCritic("m", timeout_s=86_400)

    @pytest.mark.parametrize("url", ["http://localhost:11434", "https://ollama.example.com", "http://10.0.0.5:11434/"])
    def test_http_and_https_accepted(self, url: str) -> None:
        OllamaCritic("m", base_url=url)

    @pytest.mark.parametrize("timeout", [0, -1, float("nan")])
    def test_bad_timeout_rejected(self, timeout: float) -> None:
        with pytest.raises(ValueError, match="timeout_s"):
            OllamaCritic("m", timeout_s=timeout)

    @pytest.mark.parametrize("model", ["", "  ", None])
    def test_empty_model_rejected(self, model: Any) -> None:
        with pytest.raises(ValueError, match="model"):
            OllamaCritic(model)


class TestOllamaCriticTransport:
    def test_request_url_method_headers_and_payload(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _install(monkeypatch, FakeUrlopen(_chat_body('{"decision": "reject", "reasons": ["fabricated claim"]}')))
        critic = OllamaCritic("gemma3:27b", base_url="http://ollama.example.com:9999/", temperature=0.2, timeout_s=7.5)

        verdict = critic.critique("draft text", ["[block/x] c: m"], "a summary")

        assert verdict.decision == "reject"
        assert verdict.reasons == ("fabricated claim",)
        (request,) = fake.requests
        assert request.full_url == "http://ollama.example.com:9999/api/chat"  # trailing slash not doubled
        assert request.get_method() == "POST"
        assert request.get_header("Content-type") == "application/json"
        payload = json.loads(request.data)  # type: ignore[arg-type]
        assert payload["model"] == "gemma3:27b"
        assert payload["stream"] is False
        assert payload["format"] == "json"
        assert payload["options"] == {"temperature": 0.2}
        (message,) = payload["messages"]
        assert message["role"] == "user"
        assert "draft text" in message["content"]
        assert "[block/x] c: m" in message["content"]
        assert "a summary" in message["content"]

    def test_default_base_url_is_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _install(monkeypatch, FakeUrlopen(_chat_body('{"decision": "accept"}')))
        OllamaCritic("m").critique("d", [])
        assert fake.requests[0].full_url == "http://localhost:11434/api/chat"

    def test_timeout_is_passed_to_urlopen(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _install(monkeypatch, FakeUrlopen(_chat_body('{"decision": "accept"}')))
        OllamaCritic("m", timeout_s=3.0).critique("d", [])
        assert fake.timeouts == [3.0]

    def test_default_timeout_is_finite(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _install(monkeypatch, FakeUrlopen(_chat_body('{"decision": "accept"}')))
        OllamaCritic("m").critique("d", [])
        assert fake.timeouts[0] is not None and 0 < fake.timeouts[0] < float("inf")

    def test_http_error_status_propagates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        error = urllib.error.HTTPError("http://x/api/chat", 500, "Server Error", None, io.BytesIO(b"boom"))  # type: ignore[arg-type]
        _install(monkeypatch, FakeUrlopen(raises=error))
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m").critique("draft", [])
        assert info.value.code == 500

    def test_connection_failure_propagates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch, FakeUrlopen(raises=urllib.error.URLError("connection refused")))
        with pytest.raises(urllib.error.URLError):
            OllamaCritic("m").critique("draft", [])

    def test_timeout_propagates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch, FakeUrlopen(raises=TimeoutError("timed out")))
        with pytest.raises(TimeoutError):
            OllamaCritic("m").critique("draft", [])

    @pytest.mark.parametrize(
        "body",
        [b"<html>gateway</html>", b"", b"\xff\xfe", b"[1, 2]", b'"text"', b"{}", b'{"message": null}', b'{"message": {}}'],
    )
    def test_unreadable_server_body_becomes_revise_never_accept(
        self, monkeypatch: pytest.MonkeyPatch, body: bytes
    ) -> None:
        _install(monkeypatch, FakeUrlopen(body))
        verdict = OllamaCritic("m").critique("draft", [])
        assert verdict.decision == "revise"

    def test_non_string_content_is_read_as_unreadable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch, FakeUrlopen(json.dumps({"message": {"content": {"decision": "accept"}}}).encode()))
        assert OllamaCritic("m").critique("draft", []).decision == "revise"

    def test_invalid_json_content_becomes_revise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch, FakeUrlopen(_chat_body("The draft reads fine")))
        verdict = OllamaCritic("m").critique("draft", [])
        assert verdict.decision == "revise"
        assert verdict.raw_response == "The draft reads fine"

    def test_satisfies_the_critic_protocol(self) -> None:
        critic: Critic = OllamaCritic("m")
        assert critic.model == "m"

    def test_the_payload_holds_exactly_the_documented_fields(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _install(monkeypatch, FakeUrlopen(_chat_body('{"decision": "accept"}')))
        OllamaCritic("gemma3:27b", temperature=0.4).critique("DRAFT-MARK", ["SIGNAL-MARK"], "TRAJECTORY-MARK")
        (request,) = fake.requests
        payload = json.loads(request.data)  # type: ignore[arg-type]
        assert set(payload) == {"model", "messages", "stream", "format", "options"}
        assert set(payload["options"]) == {"temperature"}
        assert [m["role"] for m in payload["messages"]] == ["user"]
        content = payload["messages"][0]["content"]
        for mark in ("DRAFT-MARK", "SIGNAL-MARK", "TRAJECTORY-MARK"):
            assert mark in content
        assert sorted(k.lower() for k in request.headers) == ["content-type"]  # no credential or other header

    def test_the_trajectory_summary_is_left_out_of_the_payload_when_not_given(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _install(monkeypatch, FakeUrlopen(_chat_body('{"decision": "accept"}')))
        OllamaCritic("m").critique("d", ["s"])
        content = json.loads(fake.requests[0].data)["messages"][0]["content"]  # type: ignore[arg-type]
        assert "TRAJECTORY SUMMARY" not in content

    def test_the_response_is_read_with_a_size_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _install(monkeypatch, FakeUrlopen(_chat_body('{"decision": "accept"}')))
        OllamaCritic("m").critique("d", [])
        assert fake.responses[0].read_sizes == [4 * 1024 * 1024 + 1]

    def test_a_response_at_the_limit_is_read(self, monkeypatch: pytest.MonkeyPatch) -> None:
        limit = 4 * 1024 * 1024
        prefix = b'{"message": {"content": "'
        suffix = b'"}}'
        body = prefix + b"x" * (limit - len(prefix) - len(suffix)) + suffix
        assert len(body) == limit
        _install(monkeypatch, FakeUrlopen(body))
        assert OllamaCritic("m").critique("d", []).decision == "revise"  # read fully; the content is not a decision

    def test_a_response_over_the_limit_is_an_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch, FakeUrlopen(b" " * (4 * 1024 * 1024 + 1)))
        with pytest.raises(ValueError, match="larger than"):
            OllamaCritic("m").critique("d", [])

    def test_a_deeply_nested_response_body_becomes_revise(self, monkeypatch: pytest.MonkeyPatch) -> None:
        _install(monkeypatch, FakeUrlopen(b"[" * 100000))
        verdict = OllamaCritic("m").critique("d", [])
        assert verdict.decision == "revise"
        assert "not valid JSON" in verdict.reasons[0]


class TestCallableCritic:
    def test_critique_returns_parsed_verdict_and_receives_the_prompt(self) -> None:
        seen: list[str] = []

        def complete(prompt: str) -> str:
            seen.append(prompt)
            return '{"decision": "reject", "reasons": ["bad"]}'

        critic = CallableCritic("gemma3:27b", complete)
        verdict = critic.critique("the draft", ["[warn/s] c: m"], "summary text")

        assert critic.model == "gemma3:27b"
        assert verdict == CriticVerdict("reject", ("bad",), '{"decision": "reject", "reasons": ["bad"]}')
        (prompt,) = seen
        assert prompt == build_prompt("the draft", ["[warn/s] c: m"], "summary text")

    @pytest.mark.parametrize("answer", ["nope", "[]", '{"decision": "maybe"}', "", None])
    def test_unreadable_answers_become_revise(self, answer: Any) -> None:
        assert CallableCritic("m", lambda prompt: answer).critique("d", []).decision == "revise"

    def test_exception_from_complete_propagates(self) -> None:
        def complete(prompt: str) -> str:
            raise RuntimeError("sdk failed")

        with pytest.raises(RuntimeError, match="sdk failed"):
            CallableCritic("m", complete).critique("d", [])

    def test_constructor_validates(self) -> None:
        with pytest.raises(ValueError, match="model"):
            CallableCritic("", lambda prompt: "")
        with pytest.raises(TypeError, match="callable"):
            CallableCritic("m", "not callable")  # type: ignore[arg-type]

    def test_makes_no_network_call(self, monkeypatch: pytest.MonkeyPatch) -> None:
        fake = _install(monkeypatch, FakeUrlopen(b"{}"))
        CallableCritic("m", lambda prompt: '{"decision": "accept"}').critique("d", [])
        assert fake.requests == []
