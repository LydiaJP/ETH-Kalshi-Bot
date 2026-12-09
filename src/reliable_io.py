
import json
import time
import os
from pathlib import Path
from contextlib import contextmanager
from uuid import uuid4


def retry_io(operation, attempts=4):
    for attempt in range(attempts):
        try:
            return operation()
        except (OSError, json.JSONDecodeError):
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def read_json(path):
    path = Path(path)
    return retry_io(
        lambda: json.loads(
            path.read_text(encoding="utf-8-sig")
        )
    )


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.parent / (
        uuid4().hex + ".tmp"
    )

    try:
        with temporary.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())

        retry_io(
            lambda: os.replace(temporary, path)
        )

    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def worker_lock(path):
    if os.name == "nt":
        import msvcrt
    else:
        import fcntl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("a+b") as lock:
        lock.seek(0, 2)

        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()

        lock.seek(0)

        try:
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            raise SystemExit(
                "Duplicate worker blocked: "
                + str(path)
            )

        try:
            yield
        finally:
            lock.seek(0)
            if os.name == "nt":
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
