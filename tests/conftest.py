"""No test may open a real socket or resolve a network name."""

import socket

import pytest


@pytest.fixture(autouse=True)
def block_real_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Real socket or DNS is forbidden; use a local MockTransport.")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
