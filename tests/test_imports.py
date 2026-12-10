"""Import isolation: importing the package must load no third-party module, and no package file may name one."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

_PROBE = """
import json, sys
before = set(sys.modules)
import grounded_critic
import grounded_critic.budget, grounded_critic.critic, grounded_critic.family
import grounded_critic.loop, grounded_critic.shadow, grounded_critic.signals, grounded_critic.verdict
loaded = {name.split(".")[0] for name in set(sys.modules) - before}
stdlib = set(sys.stdlib_module_names)
print(json.dumps(sorted(m for m in loaded if m not in stdlib and m != "grounded_critic")))
"""


def test_importing_the_package_loads_no_third_party_module() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        check=True,
        capture_output=True,
        text=True,
        env={"PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1", "PATH": ""},
    )
    assert json.loads(result.stdout) == []


def _imported_top_level_names(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


@pytest.mark.parametrize("path", sorted((SRC / "grounded_critic").glob("*.py")), ids=lambda p: p.name)
def test_every_source_import_is_stdlib_or_the_package(path: Path) -> None:
    allowed = set(sys.stdlib_module_names) | {"grounded_critic", "__future__"}
    assert _imported_top_level_names(path) <= allowed


def test_package_is_typed() -> None:
    assert (SRC / "grounded_critic" / "py.typed").is_file()


def test_version_matches_pyproject() -> None:
    import grounded_critic

    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{grounded_critic.__version__}"' in text


def test_every_exported_name_exists() -> None:
    import grounded_critic

    for name in grounded_critic.__all__:
        assert hasattr(grounded_critic, name), name
