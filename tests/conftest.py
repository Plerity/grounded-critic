"""Shared fixtures: no test may open a network connection, and the lineage registry starts empty."""

from __future__ import annotations

from collections.abc import Iterator
import socket
from typing import Any

import pytest

import grounded_critic

_REAL_CONNECT = socket.socket.connect
_REAL_CREATE_CONNECTION = socket.create_connection
_PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "ftp_proxy")


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def loopback_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let a test connect to ``127.0.0.1`` (a stub server it started itself) and to nothing else."""

    def guarded_connect(self: socket.socket, address: Any) -> None:
        host = address[0] if isinstance(address, tuple) else address
        if host != "127.0.0.1":
            raise AssertionError(f"a test tried to connect to {host!r}, not the loopback stub")
        _REAL_CONNECT(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket, "create_connection", _REAL_CREATE_CONNECTION)
    for variable in _PROXY_VARIABLES:  # a proxy in the environment would carry the request elsewhere
        monkeypatch.delenv(variable, raising=False)
        monkeypatch.delenv(variable.upper(), raising=False)


@pytest.fixture(autouse=True)
def _clean_lineage_registry() -> Iterator[None]:
    grounded_critic.clear_registered_lineage()
    yield
    grounded_critic.clear_registered_lineage()
