"""Independent, bounded V5.1 worker. No paid provider is constructed here."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import sqlite3
from threading import Event, Thread
from time import sleep

from .execution_policy import enforce
from .traced_demo import TracedDemo
from . import telemetry as otel
from .task_queue import GLOBAL_WORKERS, LeaseLost, Queue
from .v4_screen import LocalModel, StructuredProvider
from .workflow import Workflow


class DemoProvider:
    model = "demo"

    @contextmanager
    def task_trace(self, run_id, emit):
        yield

    def chat(self):
        return TracedDemo()


def offline_provider(run):
    if run["mode"] == "live" and not run.get("v4"):
        raise ValueError("Paid provider disabled")
    if run.get("v4"):
        local = LocalModel() if run["mode"] == "live" and run["records"] else None
        return StructuredProvider(run["v4"]["confirmed"], local)
    return DemoProvider()


class Worker:
    def __init__(self, queue, provider=offline_provider, snapshot=None):
        self.queue = queue
        self.provider = provider
        self.snapshot = snapshot

    def heartbeat(self, lease, done):
        while not done.wait(self.queue.lease_seconds / 3):
            try:
                lease.renew()
            except LeaseLost:
                return
            except sqlite3.OperationalError:
                # Retry while time remains. Fenced commits and dispatch reject an expired lease.
                continue

    def run_claim(self, lease):
        with otel.task_span(self.queue.flow, lease.run_id, "worker.claim") as traced:
            if traced is not None:
                with self.queue.flow.connection() as db:
                    otel.remember(db, lease.run_id)
            return self.execute_claim(lease, traced)

    def execute_claim(self, lease, traced):
        done = Event()
        heartbeat = Thread(target=self.heartbeat, args=(lease, done), daemon=True)
        heartbeat.start()
        error = None
        try:
            flow = self.queue.flow
            run = flow.get(lease.run_id)
            if run["mode"] == "live" and not run.get("v4"):
                raise ValueError("Paid provider disabled")
            seen = {row["id"] for row in run["rows"]}
            pmid = next((record["id"] for record in run["records"] if record["id"] not in seen), None)
            provider = self.provider(run) if run["stage"] == "retrieved" else None
            snapshot = self.snapshot(run) if self.snapshot and run["stage"] == "draft" else None
            with enforce(lease):
                result = flow.execute(lease.run_id, managed=lease, provider=provider,
                                      snapshot=snapshot, pmid=pmid, max_papers=1)
            if result["stage"] == run["stage"] and len(result["rows"]) == len(seen):
                error = RuntimeError("no managed checkpoint")
        except Exception as exc:
            error = exc
            from .fault_attribution import classify
            otel.fail(traced, classify(exc))
        finally:
            done.set()
            heartbeat.join()
        try:
            lease.finish(error)
        except LeaseLost:
            otel.fail(traced, "worker_interrupted")
            return

    def once(self):
        lease = self.queue.claim()
        if lease is None:
            return False
        self.run_claim(lease)
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("instance/runs.sqlite3"))
    parser.add_argument("--workers", type=int, default=2, choices=range(1, GLOBAL_WORKERS + 1))
    args = parser.parse_args()
    worker = Worker(Queue(Workflow(args.db)))
    stop = Event()

    def loop():
        while not stop.is_set():
            try:
                if worker.once():
                    continue
            except sqlite3.OperationalError:
                # Leave the lease for expiry if SQLite cannot commit the transition.
                print("SQLite temporarily unavailable; worker backing off", flush=True)
            stop.wait(0.25)

    print(f"V5.1 Worker | {args.workers} threads | managed API budget CNY 0", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        threads = [pool.submit(loop) for _ in range(args.workers)]
        try:
            while not any(thread.done() for thread in threads):
                sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()
        for thread in threads:
            thread.result()


if __name__ == "__main__":
    main()
