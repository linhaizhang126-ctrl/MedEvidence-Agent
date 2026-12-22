"""Single-host anonymous NCBI pacing without private application databases."""

from contextlib import contextmanager, closing
import os
from pathlib import Path
import sqlite3
from time import monotonic, sleep

from .execution_policy import ACTIVE, TOOL_DEADLINE

INTERVAL = 0.35


@contextmanager
def slot(timeout):
    setting = os.getenv("EVIDENCE_PUBMED_GATE")
    target = (Path(setting) if setting else
              Path(__file__).resolve().parents[1] / "instance" / "pubmed-public-rate.sqlite3").resolve()
    if not target.name.endswith("-public-rate.sqlite3"):
        raise ValueError("PubMed gate must use a dedicated public-rate database")
    target.parent.mkdir(parents=True, exist_ok=True)
    deadline = monotonic() + timeout
    tool_deadline = TOOL_DEADLINE.get()
    if tool_deadline is not None:
        deadline = min(deadline, tool_deadline)

    def remaining():
        if lease := ACTIVE.get():
            lease.check()
        available = deadline - monotonic()
        if available <= 0:
            raise TimeoutError("public PubMed gate deadline")
        return available

    with closing(sqlite3.connect(target, timeout=0)) as conn:
        while True:
            remaining()
            try:
                conn.execute("BEGIN IMMEDIATE")
                break
            except sqlite3.OperationalError as error:
                if getattr(error, "sqlite_errorcode", None) not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
                    raise
                sleep(min(0.025, remaining()))
        # Delay every new owner, including the first owner after a crashed process.
        if remaining() <= INTERVAL:
            raise TimeoutError("public PubMed gate deadline")
        sleep(INTERVAL)
        yield remaining()
