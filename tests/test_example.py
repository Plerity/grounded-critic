"""The shipped example runs, and shows what it claims to show."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import subprocess
import sys

import pytest

from grounded_critic import FamilyIndependenceError, SameFamilyError, VerifierVerdict

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "basic.py"


def _load_example():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location("grounded_critic_example_basic", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_example_shows_grounded_ungrounded_and_a_refusal(capsys: pytest.CaptureFixture[str]) -> None:
    results = _load_example().main()

    grounded = results["grounded"]
    ungrounded = results["ungrounded"]
    assert isinstance(grounded, VerifierVerdict) and isinstance(ungrounded, VerifierVerdict)
    assert (grounded.grounded, grounded.decision, grounded.critic_model) == (True, "revise", "gemma3:27b")
    assert [s.code for s in grounded.signals] == ["wrong_type"]
    assert (ungrounded.grounded, ungrounded.decision, ungrounded.critic_model) == (False, "accept", None)
    assert isinstance(results["refusal"], SameFamilyError)
    assert isinstance(results["refusal"], FamilyIndependenceError)

    out = capsys.readouterr().out.splitlines()
    assert out == [
        "grounded  : decision=revise grounded=True critic_model=gemma3:27b",
        "ungrounded: decision=accept grounded=False critic_model=None",
        "refused    : SameFamilyError",
    ]


def test_example_runs_as_a_script() -> None:
    result = subprocess.run(
        [sys.executable, str(EXAMPLE)],
        check=True,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(ROOT / "src"), "PYTHONDONTWRITEBYTECODE": "1", "PATH": ""},
    )
    assert "grounded  : decision=revise grounded=True" in result.stdout
    assert "ungrounded: decision=accept grounded=False critic_model=None" in result.stdout
    assert "refused    : SameFamilyError" in result.stdout
    assert result.stderr == ""
