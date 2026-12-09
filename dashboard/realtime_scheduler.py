
import argparse
import subprocess
import sys
import time
import msvcrt

from pathlib import Path
from datetime import datetime, timezone


TASKS = {
    "evaluation": "src.realtime_evaluation",
    "growth": "src.growth_forecast",
}

ROOT = Path(__file__).resolve().parents[1]


def run(task, interval):

    directory = ROOT / "data" / "services"
    directory.mkdir(parents=True, exist_ok=True)

    lock_path = directory / f"v5_{task}.lock"

    with lock_path.open("a+b") as lock:

        lock.seek(0, 2)

        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()

        lock.seek(0)

        try:
            msvcrt.locking(
                lock.fileno(),
                msvcrt.LK_NBLCK,
                1,
            )
        except OSError:
            raise SystemExit(
                f"Scheduler already running: {task}"
            )

        print("=" * 60)
        print(f"V5 SCHEDULER: {task.upper()}")
        print(f"Interval: {interval} seconds")
        print("Research only")
        print("Real-money trading: DISABLED")
        print("=" * 60)

        try:

            while True:

                started = time.monotonic()

                print(
                    datetime.now(timezone.utc).isoformat(),
                    f"Running {TASKS[task]}",
                    flush=True,
                )

                try:

                    result = subprocess.run(
                        [
                            sys.executable,
                            "-u",
                            "-m",
                            TASKS[task],
                        ],
                        cwd=ROOT,
                        timeout=120,
                        check=False,
                    )

                    print(
                        "Task completed:",
                        result.returncode,
                        flush=True,
                    )

                except subprocess.TimeoutExpired:
                    print(
                        "Task timed out",
                        flush=True,
                    )

                except Exception as error:
                    print(
                        "Task error:",
                        error,
                        flush=True,
                    )

                elapsed = time.monotonic() - started

                time.sleep(
                    max(1, interval - elapsed)
                )

        except KeyboardInterrupt:
            print("Scheduler stopped.")

        finally:

            lock.seek(0)

            msvcrt.locking(
                lock.fileno(),
                msvcrt.LK_UNLCK,
                1,
            )


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--task",
        required=True,
        choices=TASKS.keys(),
    )

    parser.add_argument(
        "--interval",
        type=int,
        default=60,
    )

    args = parser.parse_args()

    if args.interval < 30:
        parser.error(
            "Minimum interval is 30 seconds."
        )

    run(args.task, args.interval)
