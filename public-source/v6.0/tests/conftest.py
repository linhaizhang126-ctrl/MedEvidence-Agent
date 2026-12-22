"""No test may open a real socket or resolve a network name."""

import socket

import pytest


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch, tmp_path):
    monkeypatch.setenv("EVIDENCE_PUBMED_GATE", str(tmp_path / "test-public-rate.sqlite3"))
    def forbidden(*args, **kwargs):
        pytest.fail("Real socket or DNS is forbidden; use a local MockTransport.")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
