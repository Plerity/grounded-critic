"""Every runnable ``python`` block in the README is executed, and printed output is compared with the README."""

from __future__ import annotations

from pathlib import Path
import re

import pytest

README = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")

# A fenced block: ```<info>\n<body>```; a block directly followed by a ```text block is its expected output.
_FENCE = re.compile(r"```([^\n]*)\n(.*?)```", re.DOTALL)


def _runnable_blocks() -> list[tuple[str, str | None]]:
    blocks = list(_FENCE.finditer(README))
    out: list[tuple[str, str | None]] = []
    for index, match in enumerate(blocks):
        if match.group(1).strip() != "python":
            continue
        expected: str | None = None
        if index + 1 < len(blocks):
            following = blocks[index + 1]
            between = README[match.end() : following.start()]
            if following.group(1).strip() == "text" and between.strip() == "":
                expected = following.group(2)
        out.append((match.group(2), expected))
    return out


def test_readme_has_runnable_blocks() -> None:
    assert len(_runnable_blocks()) >= 3


@pytest.mark.parametrize(("code", "expected"), _runnable_blocks())
def test_readme_block_runs_and_prints_what_the_readme_says(
    code: str, expected: str | None, capsys: pytest.CaptureFixture[str]
) -> None:
    exec(compile(code, "<README>", "exec"), {"__name__": "__readme__"})  # noqa: S102
    printed = capsys.readouterr().out
    if expected is not None:
        assert printed == expected


def test_readme_names_both_invariants_and_the_limits() -> None:
    for phrase in (
        "No ungrounded critique",
        "No same-family judging",
        "fails closed",
        "## Limits",
        "## Related work",
        "## How this was written",
        "no trademark license is granted",
    ):
        assert phrase in README, phrase
