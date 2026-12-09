"""Publish consistent research batches without touching trading balances."""

import threading
import msvcrt
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "data/forward_evaluation"
SHADOW = ROOT / "data/shadow_evaluation"

JOBS = (
    "forward_evaluator",
    "model_evaluation",
    "edge_analysis",
    "execution_stress_test",
)


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")

    try:
        temp.write_text(
            json.dumps(value, indent=2),
            encoding="utf-8",
        )

        for i in range(8):
            try:
                os.replace(temp, path)
                return
            except PermissionError:
                if i == 7:
                    raise
                time.sleep(0.15 * (i + 1))

    finally:
        temp.unlink(missing_ok=True)


def stamp():
    return datetime.now(timezone.utc).isoformat()


def batch():
    from dashboard.model_analytics import (
        load_research,
        validate_reports,
    )

    BASE.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="eth-research-") as tmp:
        p = Path(tmp)

        shutil.copytree(
            ROOT / "src",
            p / "src",
            ignore=shutil.ignore_patterns("__pycache__"),
        )

        shutil.copy2(
            ROOT / "config.yaml",
            p / "config.yaml",
        )

        import yaml

        cfg = yaml.safe_load((p / "config.yaml").read_text())

        cfg["database"]["path"] = str((ROOT / cfg["database"]["path"]).resolve())

        (p / "config.yaml").write_text(yaml.safe_dump(cfg))

        h = p / "data/live/predictions"
        h.mkdir(parents=True)

        shutil.copy2(
            ROOT / "data/live/predictions/prediction_history.csv",
            h / "prediction_history.csv",
        )

        out = p / "data/forward_evaluation"
        out.mkdir(parents=True)

        pointer = BASE / "current_batch.json"
        previous = BASE

        if pointer.exists():
            previous = BASE / "batches" / json.loads(pointer.read_text())["batch"]

        if (previous / "settlements.json").exists():
            shutil.copy2(
                previous / "settlements.json",
                out / "settlements.json",
            )

        for job in JOBS:
            print("Running", job, flush=True)

            subprocess.run(
                [sys.executable, "-m", "src." + job],
                cwd=p,
                check=True,
                timeout=900,
            )

        reports, errors = load_research(out)

        issues = validate_reports(reports) if not errors else []

        if errors or issues:
            raise RuntimeError(str((errors, issues)))

        name = uuid.uuid4().hex
        dest = BASE / "batches" / name

        dest.parent.mkdir(exist_ok=True)
        shutil.copytree(out, dest)

        atomic(
            pointer,
            {
                "batch": name,
                "published_at": stamp(),
            },
        )

        return name


def shadow_batch(source=None, db=None, base=None):
    from .shadow_analytics import run as analytics
    from .shadow_reconciliation import run as reconcile

    base = base or SHADOW

    source = source or ROOT / "data/live/shadow/decisions.jsonl"

    if db is None:
        import yaml

        cfg = yaml.safe_load((ROOT / "config.yaml").read_text())

        db = (ROOT / cfg["database"]["path"]).resolve()

    with tempfile.TemporaryDirectory(prefix="eth-shadow-") as tmp:
        p = Path(tmp)
        captured = p / "decisions.jsonl"
        out = p / "reports"

        if source.exists():
            data = source.read_bytes()

            # Defer incomplete records until the next cycle.
            if data and not data.endswith(b"\n"):
                data = data[: data.rfind(b"\n") + 1]

            captured.write_bytes(data)

        a = analytics(captured, out)
        r = reconcile(captured, db, out)

        for key in (
            "evaluations",
            "unique_signals",
            "invalid_lines",
            "conflicting_duplicates",
        ):
            if a[key] != r[key]:
                raise RuntimeError("Shadow report mismatch: " + key)

        name = uuid.uuid4().hex
        dest = base / "batches" / name

        dest.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        shutil.copytree(out, dest)

        atomic(
            base / "current_batch.json",
            {
                "batch": name,
                "published_at": stamp(),
            },
        )

        return name


def shadow_cycle():
    try:
        atomic(
            SHADOW / "coordinator_status.json",
            {
                "status": "RUNNING",
                "timestamp": stamp(),
            },
        )

        name = shadow_batch()

        atomic(
            SHADOW / "coordinator_status.json",
            {
                "status": "READY",
                "timestamp": stamp(),
                "batch": name,
            },
        )

        print(
            "PASS: shadow batch",
            name,
            flush=True,
        )

        return True

    except Exception as e:
        print(
            "Shadow research error:",
            e,
            file=sys.stderr,
            flush=True,
        )

        try:
            atomic(
                SHADOW / "coordinator_status.json",
                {
                    "status": "ERROR",
                    "timestamp": stamp(),
                    "error": str(e),
                },
            )

        except Exception as status_error:
            print(
                "Shadow status error:",
                status_error,
                file=sys.stderr,
            )

        return False


def shadow_loop(stop, interval):
    while not stop.is_set():
        shadow_cycle()
        stop.wait(interval)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--once",
        action="store_true",
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=1800,
    )

    parser.add_argument(
        "--shadow-interval",
        type=int,
        default=60,
    )

    parser.add_argument(
        "--test",
        action="store_true",
    )

    a = parser.parse_args()

    if a.test:
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "pointer.json"

            atomic(p, {"batch": "one"})
            atomic(p, {"batch": "two"})

            assert json.loads(p.read_text())["batch"] == "two"

        print("PASS: atomic pointer publication")
        return

    if a.shadow_interval < 30:
        parser.error("shadow interval must be at least 30 seconds")

    if a.interval < 60:
        parser.error("interval must be at least 60 seconds")

    BASE.mkdir(parents=True, exist_ok=True)

    lock = BASE / "coordinator.lock"

    # WINDOWS MANAGED RESEARCH LOCK

    lock_handle = open(lock, "a+b")

    try:
        lock_handle.seek(0, os.SEEK_END)

        if lock_handle.tell() == 0:
            lock_handle.write(b"0")
            lock_handle.flush()

        lock_handle.seek(0)

        msvcrt.locking(
            lock_handle.fileno(),
            msvcrt.LK_NBLCK,
            1,
        )

    except OSError as exc:
        lock_handle.close()

        print(
            "Research coordinator lock unavailable:",
            exc,
            file=sys.stderr,
        )

        raise SystemExit(1)

    stop = threading.Event()
    worker = None

    try:
        print(
            "PASS: Research coordinator lock acquired",
            flush=True,
        )

        if a.once:
            if not shadow_cycle():
                raise RuntimeError("Shadow batch failed")

        else:
            worker = threading.Thread(
                target=shadow_loop,
                args=(stop, a.shadow_interval),
                name="shadow-research",
            )

            worker.start()

        while True:
            try:
                atomic(
                    BASE / "coordinator_status.json",
                    {
                        "status": "RUNNING",
                        "timestamp": stamp(),
                    },
                )

                name = batch()

                atomic(
                    BASE / "coordinator_status.json",
                    {
                        "status": "READY",
                        "timestamp": stamp(),
                        "batch": name,
                    },
                )

                print("PASS: published", name)

            except Exception as e:
                atomic(
                    BASE / "coordinator_status.json",
                    {
                        "status": "ERROR",
                        "timestamp": stamp(),
                        "error": str(e),
                    },
                )

                print(
                    "Research error:",
                    e,
                    file=sys.stderr,
                )

                if a.once:
                    raise

            if a.once:
                break

            time.sleep(a.interval)

    except KeyboardInterrupt:
        print("Research stopped")

    finally:
        stop.set()

        if worker is not None:
            worker.join()

        try:
            lock_handle.seek(0)

            msvcrt.locking(
                lock_handle.fileno(),
                msvcrt.LK_UNLCK,
                1,
            )

        finally:
            lock_handle.close()

        print(
            "PASS: Research coordinator lock released",
            flush=True,
        )


if __name__ == "__main__":
    main()
