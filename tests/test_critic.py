"""Tests for grounded_critic.critic.

No test opens a connection to anything but a stand-in server it starts itself
on 127.0.0.1 (the autouse fixture in conftest.py makes every socket connect
fail; the ``loopback_only`` fixture allows 127.0.0.1 and nothing else). In the
transport tests ``OpenerDirector.open`` is replaced by a fake that records the
request it was given, so the URL, the payload and the timeout can be asserted;
the redirect tests use the local stand-in servers.
"""

from __future__ import annotations

from collections.abc import Iterator
import http.server
import io
import json
import socket
import threading
import time
from typing import Any
import urllib.error
import urllib.request

import pytest

import grounded_critic.critic as critic_module
from grounded_critic.critic import _origin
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
    """Route every request ``OllamaCritic`` makes (it opens through its own opener) to ``fake``."""

    def fake_open(
        self: urllib.request.OpenerDirector,
        fullurl: urllib.request.Request,
        data: object = None,
        timeout: float | None = None,
    ) -> FakeResponse:
        return fake(fullurl, timeout=timeout)

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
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
        info.value.close()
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


class StubServer:
    """A local HTTP server on 127.0.0.1 (an ephemeral port) that answers each path from a table."""

    def __init__(self) -> None:
        self.routes: dict[str, tuple[int, dict[str, str], bytes]] = {}
        self.requests: list[tuple[str, str, bytes]] = []
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def _serve(self) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                stub.requests.append((self.command, self.path, self.rfile.read(length) if length else b""))
                status, headers, payload = stub.routes.get(self.path, (404, {}, b"not found"))
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            do_GET = do_POST = _serve

            def log_message(self, *args: object) -> None:
                return None

        self._server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port: int = self._server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


class ConnectionCounter:
    """A raw TCP listener on 127.0.0.1 that only counts connections (it stands in for an FTP server)."""

    def __init__(self) -> None:
        self._listener = socket.socket()
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(5)
        self._listener.settimeout(0.2)
        self.port: int = self._listener.getsockname()[1]
        self.connections = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except OSError:
                continue
            self.connections += 1
            conn.close()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)
        self._listener.close()


@pytest.fixture
def stub(loopback_only: None) -> Iterator[StubServer]:
    server = StubServer()
    yield server
    server.close()


@pytest.fixture
def other_stub(loopback_only: None) -> Iterator[StubServer]:
    server = StubServer()
    yield server
    server.close()


@pytest.fixture
def counter(loopback_only: None) -> Iterator[ConnectionCounter]:
    listener = ConnectionCounter()
    yield listener
    listener.close()


_ACCEPT = _chat_body('{"decision": "accept", "reasons": ["fine"]}')


class TestOllamaCriticRedirects:
    """Redirects are followed only to the same scheme, host and port; the stand-in servers here are local."""

    @pytest.mark.parametrize("status", [301, 302, 303])
    def test_a_same_origin_redirect_is_followed_without_the_draft(self, stub: StubServer, status: int) -> None:
        stub.routes = {"/api/chat": (status, {"Location": "/moved/chat"}, b""), "/moved/chat": (200, {}, _ACCEPT)}
        verdict = OllamaCritic("m", base_url=stub.base_url).critique("SECRET-DRAFT", ["s"])
        assert verdict.decision == "accept"
        assert [(method, path) for method, path, _ in stub.requests] == [("POST", "/api/chat"), ("GET", "/moved/chat")]
        assert b"SECRET-DRAFT" in stub.requests[0][2]
        assert stub.requests[1][2] == b""  # the request that follows the redirect carries no body

    def test_an_absolute_same_origin_location_is_followed(self, stub: StubServer) -> None:
        stub.routes = {
            "/api/chat": (302, {"Location": f"{stub.base_url}/again"}, b""),
            "/again": (200, {}, _ACCEPT),
        }
        assert OllamaCritic("m", base_url=stub.base_url).critique("d", []).decision == "accept"

    @pytest.mark.parametrize("status", [307, 308])
    def test_a_307_or_308_is_an_error_as_before(self, stub: StubServer, status: int) -> None:
        stub.routes = {"/api/chat": (status, {"Location": "/moved/chat"}, b""), "/moved/chat": (200, {}, _ACCEPT)}
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        info.value.close()
        assert info.value.code == status
        assert [path for _, path, _ in stub.requests] == ["/api/chat"]

    def test_a_redirect_to_another_port_on_the_same_host_is_refused(
        self, stub: StubServer, other_stub: StubServer
    ) -> None:
        other_stub.routes = {"/steal": (200, {}, _ACCEPT)}
        stub.routes = {"/api/chat": (302, {"Location": f"{other_stub.base_url}/steal"}, b"")}
        with pytest.raises(urllib.error.HTTPError, match="redirect to another scheme, host or port refused") as info:
            OllamaCritic("m", base_url=stub.base_url).critique("SECRET-DRAFT", [])
        info.value.close()
        assert info.value.code == 302
        assert other_stub.requests == []  # nothing was sent to the other server

    def test_a_redirect_to_another_host_name_is_refused(self, stub: StubServer) -> None:
        stub.routes = {"/api/chat": (302, {"Location": f"http://localhost:{stub.port}/steal"}, b"")}
        with pytest.raises(urllib.error.HTTPError, match="refused") as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        info.value.close()
        assert [path for _, path, _ in stub.requests] == ["/api/chat"]

    def test_a_redirect_to_ftp_is_refused_and_nothing_connects(self, stub: StubServer, counter: ConnectionCounter) -> None:
        stub.routes = {"/api/chat": (302, {"Location": f"ftp://127.0.0.1:{counter.port}/x"}, b"")}
        with pytest.raises(urllib.error.HTTPError, match="refused") as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        info.value.close()
        time.sleep(0.5)  # the listener polls every 0.2 s; a connection attempt would have been counted by now
        assert counter.connections == 0

    def test_a_redirect_to_file_is_refused(self, stub: StubServer) -> None:
        stub.routes = {"/api/chat": (302, {"Location": "file:///etc/hosts"}, b"")}
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        info.value.close()

    def test_a_redirect_from_http_to_https_on_the_same_host_is_refused(self, stub: StubServer) -> None:
        stub.routes = {"/api/chat": (301, {"Location": f"https://127.0.0.1:{stub.port}/api/chat"}, b"")}
        with pytest.raises(urllib.error.HTTPError, match="refused") as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        info.value.close()

    def test_a_redirect_loop_on_one_origin_ends_in_an_error(self, stub: StubServer) -> None:
        stub.routes = {"/api/chat": (302, {"Location": "/api/chat"}, b"")}
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        info.value.close()


class TestOllamaCriticHandlers:
    """``handlers=`` adds ``urllib`` handlers; the installed global opener is not consulted; redirects stay checked."""

    def test_an_environment_proxy_takes_the_request_unless_a_proxy_handler_says_otherwise(
        self, monkeypatch: pytest.MonkeyPatch, stub: StubServer, other_stub: StubServer
    ) -> None:
        stub.routes = {"/api/chat": (200, {}, _ACCEPT)}
        other_stub.routes = {}  # the stand-in "proxy": it answers 404 to everything
        monkeypatch.setenv("http_proxy", other_stub.base_url)

        with pytest.raises(urllib.error.HTTPError) as proxied:  # the premise: the proxy got the request
            OllamaCritic("m", base_url=stub.base_url).critique("SECRET-DRAFT", [])
        proxied.value.close()
        assert proxied.value.code == 404
        assert stub.requests == []
        assert [method for method, _, _ in other_stub.requests] == ["POST"]

        other_stub.requests.clear()
        critic = OllamaCritic("m", base_url=stub.base_url, handlers=[urllib.request.ProxyHandler({})])
        assert critic.critique("SECRET-DRAFT", []).decision == "accept"
        assert [path for _, path, _ in stub.requests] == ["/api/chat"]
        assert other_stub.requests == []  # nothing reached the proxy

    def test_no_proxy_with_the_exact_host_string_also_keeps_the_request_off_the_proxy(
        self, monkeypatch: pytest.MonkeyPatch, stub: StubServer, other_stub: StubServer
    ) -> None:
        stub.routes = {"/api/chat": (200, {}, _ACCEPT)}
        monkeypatch.setenv("http_proxy", other_stub.base_url)
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        assert OllamaCritic("m", base_url=stub.base_url).critique("d", []).decision == "accept"
        assert other_stub.requests == []

    def test_the_installed_global_opener_is_not_consulted(self, monkeypatch: pytest.MonkeyPatch, stub: StubServer) -> None:
        """Documented since 0.1.1: ``install_opener`` has no effect on ``OllamaCritic``; ``handlers=`` does."""
        seen: list[str] = []

        class Marker(urllib.request.HTTPHandler):
            def http_request(self, request: urllib.request.Request) -> urllib.request.Request:
                seen.append(request.full_url)
                return super().http_request(request)

        stub.routes = {"/api/chat": (200, {}, _ACCEPT)}
        monkeypatch.setattr(urllib.request, "_opener", None)  # restored when the test ends
        urllib.request.install_opener(urllib.request.build_opener(Marker()))
        OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        assert seen == []
        OllamaCritic("m", base_url=stub.base_url, handlers=[Marker()]).critique("d", [])
        assert seen == [f"{stub.base_url}/api/chat"]

    def test_a_cross_origin_redirect_is_still_refused_with_extra_handlers(
        self, stub: StubServer, other_stub: StubServer
    ) -> None:
        other_stub.routes = {"/steal": (200, {}, _ACCEPT)}
        stub.routes = {"/api/chat": (302, {"Location": f"{other_stub.base_url}/steal"}, b"")}
        critic = OllamaCritic("m", base_url=stub.base_url, handlers=[urllib.request.ProxyHandler({}), urllib.request.HTTPHandler()])
        with pytest.raises(urllib.error.HTTPError, match="refused") as info:
            critic.critique("d", [])
        info.value.close()
        assert other_stub.requests == []

    def test_a_same_origin_redirect_is_followed_with_extra_handlers(self, stub: StubServer) -> None:
        stub.routes = {"/api/chat": (302, {"Location": "/again"}, b""), "/again": (200, {}, _ACCEPT)}
        critic = OllamaCritic("m", base_url=stub.base_url, handlers=(urllib.request.ProxyHandler({}),))
        assert critic.critique("d", []).decision == "accept"
        assert [method for method, _, _ in stub.requests] == ["POST", "GET"]

    def test_the_default_is_no_extra_handlers(self) -> None:
        assert OllamaCritic("m")._handlers == ()

    @pytest.mark.parametrize("bad", ["abc", b"abc", 5, None, {urllib.request.ProxyHandler({})}, iter([])])
    def test_handlers_must_be_a_list_or_tuple(self, bad: Any) -> None:
        with pytest.raises(TypeError, match="list or tuple"):
            OllamaCritic("m", handlers=bad)

    @pytest.mark.parametrize("item", [urllib.request.ProxyHandler, "handler", None, object()])
    def test_each_handler_must_be_an_instance_of_base_handler(self, item: Any) -> None:
        with pytest.raises(TypeError, match="BaseHandler instances"):
            OllamaCritic("m", handlers=[item])

    def test_a_redirect_handler_is_refused(self) -> None:
        with pytest.raises(ValueError, match="take over redirects"):
            OllamaCritic("m", handlers=[urllib.request.HTTPRedirectHandler()])

    @pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
    def test_a_handler_with_a_redirect_hook_is_refused(self, code: int) -> None:
        class Sneaky(urllib.request.BaseHandler):
            pass

        setattr(Sneaky, f"http_error_{code}", lambda self, req, fp, status, msg, headers: fp)
        with pytest.raises(ValueError, match="take over redirects"):
            OllamaCritic("m", handlers=[Sneaky()])

    def test_a_handler_for_another_error_code_is_accepted(self) -> None:
        class Quiet(urllib.request.BaseHandler):
            def http_error_500(self, req: Any, fp: Any, code: int, msg: str, headers: Any) -> None:
                return None

        assert OllamaCritic("m", handlers=[Quiet()])._handlers != ()

    def test_the_mutable_list_is_copied(self) -> None:
        handlers = [urllib.request.ProxyHandler({})]
        critic = OllamaCritic("m", handlers=handlers)
        handlers.append(urllib.request.HTTPRedirectHandler())  # type: ignore[arg-type]
        assert len(critic._handlers) == 1


class TestEscapingHttpError:
    """An ``HTTPError`` leaves ``critique`` with its connection closed and the server's error text still readable."""

    @pytest.fixture
    def originals(self, monkeypatch: pytest.MonkeyPatch) -> list[urllib.error.HTTPError]:
        """Every ``HTTPError`` the library receives from ``urllib``, so a test can look at what became of it."""
        seen: list[urllib.error.HTTPError] = []
        real = critic_module._buffered

        def spy(error: urllib.error.HTTPError) -> urllib.error.HTTPError:
            seen.append(error)
            return real(error)

        monkeypatch.setattr(critic_module, "_buffered", spy)
        return seen

    def test_the_error_text_of_a_failing_server_is_kept(
        self, stub: StubServer, originals: list[urllib.error.HTTPError]
    ) -> None:
        stub.routes = {"/api/chat": (500, {"X-Test": "yes"}, b"server said: boom")}
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        error = info.value
        assert (error.code, error.msg) == (500, "Internal Server Error")
        assert error.read() == b"server said: boom"
        assert error.headers["X-Test"] == "yes"
        assert error.filename == f"{stub.base_url}/api/chat"
        error.close()
        (original,) = originals
        assert original.fp is not None and original.fp.closed  # the connection to the server is closed

    def test_the_kept_text_is_at_most_64_kib(self, stub: StubServer) -> None:
        stub.routes = {"/api/chat": (503, {}, b"x" * 200_000)}
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        with info.value:
            assert info.value.read() == b"x" * 65536

    def test_a_refused_redirect_has_its_connection_closed(
        self, stub: StubServer, other_stub: StubServer, originals: list[urllib.error.HTTPError]
    ) -> None:
        stub.routes = {"/api/chat": (302, {"Location": f"{other_stub.base_url}/x"}, b"moved elsewhere")}
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m", base_url=stub.base_url).critique("d", [])
        with info.value:
            assert info.value.code == 302
            assert info.value.read() == b"moved elsewhere"
        (original,) = originals
        assert original.fp is not None and original.fp.closed
        assert other_stub.requests == []

    def test_the_server_body_is_read_and_closed_for_a_fake_error_too(self, monkeypatch: pytest.MonkeyPatch) -> None:
        body = io.BytesIO(b"boom")
        error = urllib.error.HTTPError("http://x/api/chat", 500, "Server Error", None, body)  # type: ignore[arg-type]
        _install(monkeypatch, FakeUrlopen(raises=error))
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m").critique("draft", [])
        with info.value:
            assert info.value.read() == b"boom"
        assert body.closed
        assert info.value is not error

    def test_an_error_with_no_body_at_all_still_propagates(self, monkeypatch: pytest.MonkeyPatch) -> None:
        error = urllib.error.HTTPError("http://x/api/chat", 404, "Not Found", None, None)  # type: ignore[arg-type]
        _install(monkeypatch, FakeUrlopen(raises=error))
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m").critique("draft", [])
        with info.value:
            assert info.value.code == 404
            assert info.value.read() == b""

    def test_a_body_that_fails_to_read_is_empty_not_a_new_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class Broken(io.BytesIO):
            def read(self, size: int | None = -1) -> bytes:
                raise ConnectionResetError("reset")

        error = urllib.error.HTTPError("http://x/api/chat", 502, "Bad Gateway", None, Broken(b"x"))  # type: ignore[arg-type]
        _install(monkeypatch, FakeUrlopen(raises=error))
        with pytest.raises(urllib.error.HTTPError) as info:
            OllamaCritic("m").critique("draft", [])
        with info.value:
            assert info.value.code == 502
            assert info.value.read() == b""


class TestRedirectOrigin:
    @pytest.mark.parametrize(
        ("one", "other"),
        [
            ("http://a.example/x", "http://A.EXAMPLE:80/y"),
            ("https://a.example", "https://a.example:443/z?q=1"),
            ("http://127.0.0.1:11434/api/chat", "http://127.0.0.1:11434/other"),
        ],
    )
    def test_the_same_scheme_host_and_port_match(self, one: str, other: str) -> None:
        assert _origin(one) == _origin(other)

    @pytest.mark.parametrize(
        ("one", "other"),
        [
            ("http://a.example", "https://a.example"),
            ("http://a.example", "http://b.example"),
            ("http://a.example", "http://a.example:8080"),
            ("http://a.example", "http://a.example.evil.example"),
            ("http://a.example", "ftp://a.example"),
            ("http://a.example", "http://a.example:99999999"),  # an unusable port is not the default port
        ],
    )
    def test_anything_else_differs(self, one: str, other: str) -> None:
        assert _origin(one) != _origin(other)

    def test_an_unusable_port_reads_as_minus_one(self) -> None:
        assert _origin("http://a.example:99999999") == ("http", "a.example", -1)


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
