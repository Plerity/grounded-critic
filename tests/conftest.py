"""Shared fixtures: no test may open a network connection, and the lineage registry starts empty."""

from __future__ import annotations

from collections.abc import Iterator
import socket

import pytest

import grounded_critic


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture(autouse=True)
def _clean_lineage_registry() -> Iterator[None]:
    grounded_critic.clear_registered_lineage()
    yield
    grounded_critic.clear_registered_lineage()
