"""Tests for grounded_critic.shadow: append-only recording and the deliberate error swallowing."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest

from grounded_critic import (
    CriticVerdict,
    Signal,
    StaticSignalProvider,
    VerifierLoop,
    VerifierVerdict,
    record_verdict,
    run_shadow,
)

_SIGNAL = Signal(source="json_schema", severity="block", code="missing_key", message="no email")


def _verdict() -> VerifierVerdict:
    return VerifierVerdict(
        decision="reject",
        grounded=True,
        signals=(_SIGNAL,),
        reasons=("bad",),
        budget_multiplier=3.0,
        path_kind="high_stakes",
        proposer_model="claude-opus",
        critic_model="gemma3:27b",
    )


def _rows(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


_APPENDER = """
import sys
from grounded_critic import Signal, VerifierVerdict, record_verdict

path, worker, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
verdict = VerifierVerdict("reject", True, (Signal("s", "block", "c", "m"),), ("r",), 3.0, "p", "a", "b")
for i in range(count):
    record_verdict(verdict, path=path, record_id=f"{worker}-{i}")
"""


@dataclass
class StubCritic:
    model: str
    calls: int = 0
    raises: BaseException | None = None
    decision: str = "revise"
    seen: list[str] = field(default_factory=list)

    def critique(self, draft_text, signal_summaries, trajectory_summary=None):  # type: ignore[no-untyped-def]
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        return CriticVerdict(decision=self.decision, reasons=("r",), raw_response="{}")


class TestRecordVerdict:
    def test_appends_one_json_line_with_the_record_id(self, tmp_path: Path) -> None:
        log = tmp_path / "sub" / "verdicts.jsonl"
        record_verdict(_verdict(), path=log, record_id="draft-54")

        (row,) = _rows(log)
        assert row["record_id"] == "draft-54"
        assert row["decision"] == "reject"
        assert row["grounded"] is True
        assert row["signals"] == [
            {"source": "json_schema", "severity": "block", "code": "missing_key", "message": "no email"}
        ]
        assert "recorded_at" in row
        assert str(row["recorded_at"]).endswith("+00:00")  # UTC

    def test_record_id_defaults_to_none_and_accepts_an_int(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        record_verdict(_verdict(), path=log)
        record_verdict(_verdict(), path=log, record_id=7)
        assert [r["record_id"] for r in _rows(log)] == [None, 7]

    def test_multiple_calls_append_and_never_overwrite(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        for i in range(3):
            record_verdict(_verdict(), path=log, record_id=i)
        assert [r["record_id"] for r in _rows(log)] == [0, 1, 2]

    def test_existing_content_is_preserved(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        log.write_text('{"earlier": true}\n', encoding="utf-8")
        record_verdict(_verdict(), path=log)
        rows = _rows(log)
        assert rows[0] == {"earlier": True}
        assert len(rows) == 2

    def test_each_row_is_a_single_line(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        verdict = VerifierVerdict(
            decision="revise",
            grounded=True,
            signals=(),
            reasons=("line one\nline two",),
            budget_multiplier=1.0,
            path_kind="p",
            critic_raw_response='{"a":\n"b"}',
        )
        record_verdict(verdict, path=log, extra={"note": "multi\nline"})
        assert len(log.read_text(encoding="utf-8").splitlines()) == 1

    def test_extra_fields_are_merged_into_the_row(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        record_verdict(_verdict(), path=log, extra={"human_outcome": "rejected"})
        assert _rows(log)[0]["human_outcome"] == "rejected"

    @pytest.mark.parametrize("key", ["decision", "recorded_at", "record_id", "signals", "grounded", "critic_model"])
    def test_extra_may_not_overwrite_recorded_fields(self, tmp_path: Path, key: str) -> None:
        log = tmp_path / "v.jsonl"
        with pytest.raises(ValueError, match=key):
            record_verdict(_verdict(), path=log, extra={key: "x"})
        assert not log.exists()

    def test_creates_parent_directories(self, tmp_path: Path) -> None:
        log = tmp_path / "a" / "b" / "c" / "v.jsonl"
        record_verdict(_verdict(), path=log)
        assert log.exists()

    def test_accepts_a_string_path(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        record_verdict(_verdict(), path=str(log))
        assert len(_rows(log)) == 1

    def test_path_is_required_and_has_no_environment_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROUNDED_CRITIC_LOG", "/should/never/be/used")
        with pytest.raises(TypeError):
            record_verdict(_verdict())  # type: ignore[call-arg]

    def test_unserializable_extra_leaves_the_file_untouched(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        record_verdict(_verdict(), path=log)
        before = log.read_bytes()
        with pytest.raises(TypeError):
            record_verdict(_verdict(), path=log, extra={"bad": object()})
        with pytest.raises(ValueError):
            record_verdict(_verdict(), path=log, extra={"bad": float("nan")})
        assert log.read_bytes() == before

    def test_writes_only_the_named_file(self, tmp_path: Path) -> None:
        work = tmp_path / "work"
        work.mkdir()
        record_verdict(_verdict(), path=work / "v.jsonl")
        assert [p.name for p in work.iterdir()] == ["v.jsonl"]
        assert [p.name for p in tmp_path.iterdir()] == ["work"]

    @pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
    def test_a_new_file_is_created_owner_only(self, tmp_path: Path) -> None:
        old_umask = os.umask(0o000)  # a permissive umask must not widen the mode
        try:
            log = tmp_path / "v.jsonl"
            record_verdict(_verdict(), path=log)
        finally:
            os.umask(old_umask)
        assert stat.S_IMODE(log.stat().st_mode) == 0o600

    @pytest.mark.skipif(os.name != "posix", reason="file modes are POSIX")
    def test_an_existing_file_keeps_its_mode(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        log.write_text("", encoding="utf-8")
        log.chmod(0o640)
        record_verdict(_verdict(), path=log)
        assert stat.S_IMODE(log.stat().st_mode) == 0o640
        assert len(_rows(log)) == 1

    def test_the_file_is_opened_for_appending(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        seen: list[int] = []
        real_open = os.open

        def spy(path: object, flags: int, *args: object, **kwargs: object) -> int:
            seen.append(flags)
            return real_open(path, flags, *args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(os, "open", spy)
        record_verdict(_verdict(), path=tmp_path / "v.jsonl")
        assert len(seen) == 1
        assert seen[0] & os.O_APPEND
        assert seen[0] & os.O_WRONLY
        assert not seen[0] & os.O_TRUNC

    @pytest.mark.skipif(os.name != "posix", reason="POSIX append semantics")
    def test_concurrent_appenders_lose_no_line(self, tmp_path: Path) -> None:
        """Eight processes append 150 lines each: every line must survive (it fails if the file is not opened O_APPEND)."""
        log = tmp_path / "shared.jsonl"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), "PYTHONDONTWRITEBYTECODE": "1"}
        workers = [
            subprocess.Popen([sys.executable, "-c", _APPENDER, str(log), str(k), "150"], env=env) for k in range(8)
        ]
        for worker in workers:
            assert worker.wait(timeout=120) == 0
        rows = _rows(log)
        assert len(rows) == 8 * 150
        assert sorted(str(r["record_id"]) for r in rows) == sorted(f"{k}-{i}" for k in range(8) for i in range(150))

    @pytest.mark.skipif(os.name != "posix", reason="symbolic links")
    def test_a_symbolic_link_at_the_path_is_followed(self, tmp_path: Path) -> None:
        target = tmp_path / "real.jsonl"
        target.write_text('{"earlier": true}\n', encoding="utf-8")
        link = tmp_path / "link.jsonl"
        link.symlink_to(target)
        record_verdict(_verdict(), path=link, record_id="via-link")
        assert link.is_symlink()  # the link itself was not replaced
        rows = _rows(target)
        assert rows[0] == {"earlier": True}
        assert rows[1]["record_id"] == "via-link"

    @pytest.mark.skipif(os.name != "posix", reason="symbolic links")
    def test_a_dangling_link_creates_its_target(self, tmp_path: Path) -> None:
        target = tmp_path / "created.jsonl"
        link = tmp_path / "dangling.jsonl"
        link.symlink_to(target)
        record_verdict(_verdict(), path=link)
        assert len(_rows(target)) == 1

    def test_the_row_holds_the_documented_fields_and_not_the_draft(self, tmp_path: Path) -> None:
        log = tmp_path / "v.jsonl"
        record_verdict(_verdict(), path=log, record_id="r", extra={"note": "n"})
        (row,) = _rows(log)
        assert set(row) == {
            "recorded_at",
            "record_id",
            "decision",
            "grounded",
            "signals",
            "reasons",
            "budget_multiplier",
            "path_kind",
            "proposer_model",
            "critic_model",
            "trajectory_summarized",
            "note",
        }

    def test_io_failure_raises_from_record_verdict(self, tmp_path: Path) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        with pytest.raises(OSError):
            record_verdict(_verdict(), path=blocker / "v.jsonl")  # parent is a file, not a directory


class TestRunShadow:
    def _run(self, tmp_path: Path, critic: StubCritic, signals: tuple[Signal, ...] = (_SIGNAL,), **kwargs: object):
        return run_shadow(
            VerifierLoop(critic=critic),
            "the draft",
            path_kind="high_stakes",
            proposer_model=str(kwargs.pop("proposer_model", "claude-opus")),
            signal_provider=StaticSignalProvider(signals=signals),
            log_path=tmp_path / "shadow.jsonl",
            **kwargs,  # type: ignore[arg-type]
        )

    def test_records_the_verdict_and_returns_it(self, tmp_path: Path) -> None:
        critic = StubCritic(model="gemma3:27b", decision="reject")
        verdict = self._run(tmp_path, critic, record_id="d-1", extra={"source": "unit"})

        assert verdict is not None and verdict.decision == "reject"
        (row,) = _rows(tmp_path / "shadow.jsonl")
        assert row["record_id"] == "d-1"
        assert row["decision"] == "reject"
        assert row["source"] == "unit"

    def test_ungrounded_run_is_recorded_without_a_critic_call(self, tmp_path: Path) -> None:
        critic = StubCritic(model="gemma3:27b")
        verdict = self._run(tmp_path, critic, signals=())
        assert verdict is not None and verdict.grounded is False
        assert critic.calls == 0
        assert _rows(tmp_path / "shadow.jsonl")[0]["grounded"] is False

    def test_lineage_and_trajectory_summary_are_forwarded(self, tmp_path: Path) -> None:
        critic = StubCritic(model="gemma3:27b")
        verdict = self._run(
            tmp_path, critic, proposer_model="acme-tune", lineage={"acme-tune": "qwen3"}, trajectory_summary="s"
        )
        assert verdict is not None and verdict.trajectory_summarized is True

    def test_critic_failure_is_logged_and_swallowed(self, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
        critic = StubCritic(model="gemma3:27b", raises=ConnectionError("down"))
        with caplog.at_level(logging.WARNING, logger="grounded_critic.shadow"):
            assert self._run(tmp_path, critic) is None
        assert not (tmp_path / "shadow.jsonl").exists()
        assert "ConnectionError" in caplog.text

    def test_same_family_refusal_is_swallowed_and_the_critic_never_runs(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        critic = StubCritic(model="qwen3:32b")
        with caplog.at_level(logging.WARNING, logger="grounded_critic.shadow"):
            assert self._run(tmp_path, critic, proposer_model="qwen2.5:7b") is None
        assert critic.calls == 0
        assert "SameFamilyError" in caplog.text

    def test_unknown_family_is_swallowed_and_the_critic_never_runs(self, tmp_path: Path) -> None:
        critic = StubCritic(model="mystery")
        assert self._run(tmp_path, critic) is None
        assert critic.calls == 0

    def test_signal_provider_failure_is_swallowed(self, tmp_path: Path) -> None:
        class Broken:
            def collect(self) -> list[Signal]:
                raise RuntimeError("provider crashed")

        result = run_shadow(
            VerifierLoop(critic=StubCritic(model="gemma3:27b")),
            "d",
            path_kind="p",
            proposer_model="claude-opus",
            signal_provider=Broken(),
            log_path=tmp_path / "shadow.jsonl",
        )
        assert result is None

    def test_recording_failure_is_swallowed_and_the_verdict_still_returned(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        with caplog.at_level(logging.WARNING, logger="grounded_critic.shadow"):
            verdict = run_shadow(
                VerifierLoop(critic=StubCritic(model="gemma3:27b")),
                "d",
                path_kind="p",
                proposer_model="claude-opus",
                signal_provider=StaticSignalProvider(signals=(_SIGNAL,)),
                log_path=blocker / "shadow.jsonl",
            )
        assert verdict is not None
        assert "record failed" in caplog.text

    def test_bad_extra_is_swallowed_like_any_other_recording_error(self, tmp_path: Path) -> None:
        verdict = self._run(tmp_path, StubCritic(model="gemma3:27b"), extra={"decision": "accept"})
        assert verdict is not None
        assert not (tmp_path / "shadow.jsonl").exists()

    def test_log_line_names_the_exception_type_not_its_message(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        critic = StubCritic(model="gemma3:27b", raises=RuntimeError("detail-text-that-must-stay-out-of-the-log"))
        with caplog.at_level(logging.WARNING, logger="grounded_critic.shadow"):
            self._run(tmp_path, critic)
        assert "RuntimeError" in caplog.text
        assert "detail-text-that-must-stay-out-of-the-log" not in caplog.text

    def test_nothing_is_logged_at_any_level_beyond_the_exception_type(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        marker = "message-and-traceback-marker"
        critic = StubCritic(model="gemma3:27b", raises=RuntimeError(marker))
        with caplog.at_level(logging.DEBUG, logger="grounded_critic"):
            self._run(tmp_path, critic)
        assert caplog.records
        assert marker not in caplog.text
        assert all(record.exc_info is None for record in caplog.records)
        blocker = tmp_path / "file"
        blocker.write_text("x", encoding="utf-8")
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger="grounded_critic"):
            run_shadow(
                VerifierLoop(critic=StubCritic(model="gemma3:27b")),
                "d",
                path_kind="p",
                proposer_model="claude-opus",
                signal_provider=StaticSignalProvider(signals=(_SIGNAL,)),
                log_path=blocker / "shadow.jsonl",
            )
        assert caplog.records
        assert all(record.exc_info is None for record in caplog.records)
        assert "Traceback" not in caplog.text

    @pytest.mark.parametrize("exit_signal", [KeyboardInterrupt, SystemExit])
    def test_keyboard_interrupt_and_system_exit_are_not_swallowed_in_the_record_stage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exit_signal: type[BaseException]
    ) -> None:
        def interrupted(*args: object, **kwargs: object) -> None:
            raise exit_signal()

        monkeypatch.setattr("grounded_critic.shadow.record_verdict", interrupted)
        with pytest.raises(exit_signal):
            self._run(tmp_path, StubCritic(model="gemma3:27b"))

    @pytest.mark.parametrize("exit_signal", [KeyboardInterrupt, SystemExit])
    def test_keyboard_interrupt_and_system_exit_are_not_swallowed_in_the_loop_stage(
        self, tmp_path: Path, exit_signal: type[BaseException]
    ) -> None:
        with pytest.raises(exit_signal):
            self._run(tmp_path, StubCritic(model="gemma3:27b", raises=exit_signal()))

    def test_keyboard_interrupt_is_not_swallowed(self, tmp_path: Path) -> None:
        critic = StubCritic(model="gemma3:27b", raises=KeyboardInterrupt())
        with pytest.raises(KeyboardInterrupt):
            self._run(tmp_path, critic)

    def test_shadow_run_never_changes_the_draft_it_observes(self, tmp_path: Path) -> None:
        draft = "the draft"
        run_shadow(
            VerifierLoop(critic=StubCritic(model="gemma3:27b")),
            draft,
            path_kind="p",
            proposer_model="claude-opus",
            signal_provider=StaticSignalProvider(signals=(_SIGNAL,)),
            log_path=tmp_path / "shadow.jsonl",
        )
        assert draft == "the draft"
        assert [p.name for p in tmp_path.iterdir()] == ["shadow.jsonl"]
