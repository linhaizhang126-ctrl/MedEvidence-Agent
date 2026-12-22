"""Limits applied at the transport boundary of managed tasks only."""

from contextvars import ContextVar
from contextlib import contextmanager
from time import monotonic

ACTIVE = ContextVar("managed_execution", default=None)
TOOL_DEADLINE = ContextVar("tool_deadline", default=None)


@contextmanager
def enforce(lease):
    token = ACTIVE.set(lease)
    try:
        yield
    finally:
        ACTIVE.reset(token)


def request_timeout(kind, default, *, tokens=0):
    lease = ACTIVE.get()
    deadline = TOOL_DEADLINE.get()
    if deadline is not None and deadline <= monotonic():
        raise TimeoutError("tool_deadline")
    timeout = lease.request_timeout(kind, default, tokens) if lease else default
    if deadline is not None:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("tool_deadline")
        timeout = min(timeout, remaining)
    return timeout
