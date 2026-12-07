
from pathlib import Path
from datetime import datetime
import shutil
import ast


ROOT = Path(__file__).resolve().parent

coordinator = ROOT / "src/stream_coordinator.py"
orderbook = ROOT / "src/live_orderbook.py"


def replace_once(source, old, new):

    if source.count(old) != 1:
        raise RuntimeError(
            f"Expected exactly one matching block:\n{old}"
        )

    return source.replace(old, new, 1)


def main():

    stream = coordinator.read_text(encoding="utf-8")
    book = orderbook.read_text(encoding="utf-8")

    print("=" * 65)
    print("ETH STREAM PERFORMANCE OPTIMIZATION")
    print("=" * 65)

    # 1. Separate publication intervals.

    stream = replace_once(
        stream,
        'TICKER_FILE = OUTPUT / "latest_ticker.json"',
        '''TICKER_FILE = OUTPUT / "latest_ticker.json"

PUBLISH_INTERVAL = 0.25
RECORD_INTERVAL = 1.0
STATUS_INTERVAL = 1.0'''
    )

    # 2. Independent publication clocks.

    stream = replace_once(
        stream,
        """        self.confirmed = set()
        self.last_publish = 0""",
        """        self.confirmed = set()
        self.last_publish = 0
        self.last_record = 0
        self.last_status = 0
        self.last_ticker_publish = None"""
    )

    # 3. Allow status publication to reuse the
    # already calculated order book summary.

    stream = replace_once(
        stream,
        "    def save_status(self, status):",
        "    def save_status(self, status, summary=None):"
    )

    stream = replace_once(
        stream,
        """        summary = (
            self.book.summary()
            if self.book else {}
        )""",
        """        if summary is None:
            summary = (
                self.book.summary()
                if self.book else {}
            )"""
    )

    # 4. Include publication settings in status.

    stream = replace_once(
        stream,
        '                "message_counts": dict(self.counts),',
        '''                "message_counts": dict(self.counts),
                "publish_interval_ms": PUBLISH_INTERVAL * 1000,
                "record_interval_ms": RECORD_INTERVAL * 1000,
                "status_interval_ms": STATUS_INTERVAL * 1000,
                "max_book_age_seconds": 2.0,'''
    )

    # 5. Reset ticker publication on disconnect.

    stream = replace_once(
        stream,
        """        self.latest_ticker = None

        atomic_write(""",
        """        self.latest_ticker = None
        self.last_ticker_publish = None

        atomic_write("""
    )

    # 6. Independent recording and status schedules.

    stream = replace_once(
        stream,
        """        if self.latest_ticker:
            atomic_write(
                TICKER_FILE,
                self.latest_ticker
            )""",
        """        if (
            self.latest_ticker
            and self.latest_ticker["timestamp"]
            != self.last_ticker_publish
        ):
            atomic_write(
                TICKER_FILE,
                self.latest_ticker
            )

            self.last_ticker_publish = (
                self.latest_ticker["timestamp"]
            )"""
    )

    stream = replace_once(
        stream,
        '        if summary["ready"]:\n',
        '''        if (
            summary["ready"]
            and time.monotonic() - self.last_record
            >= RECORD_INTERVAL
        ):

            self.last_record = time.monotonic()
'''
    )

    stream = replace_once(
        stream,
        '        self.save_status("STREAMING")',
        '''        if (
            time.monotonic() - self.last_status
            >= STATUS_INTERVAL
        ):
            self.save_status("STREAMING", summary)
            self.last_status = time.monotonic()'''
    )

    # 7. Reset publication clocks for new contracts.

    stream = replace_once(
        stream,
        """            self.last_publish = 0

            while True:""",
        """            self.last_publish = 0
            self.last_record = 0
            self.last_status = 0

            while True:"""
    )

    # 8. Reduce receive timeout so quiet markets
    # do not block publication for a full second.

    stream = replace_once(
        stream,
        """                        websocket.recv(),
                        timeout=1""",
        """                        websocket.recv(),
                        timeout=PUBLISH_INTERVAL"""
    )

    stream = replace_once(
        stream,
        "- self.last_publish >= 1",
        "- self.last_publish >= PUBLISH_INTERVAL"
    )

    # 9. Tighten freshness checks.
    # Reject negative ages caused by clock changes.

    book = replace_once(
        book,
        "class LiveOrderBook:",
        """class LiveOrderBook:

    MAX_AGE_SECONDS = 2.0"""
    )

    book = replace_once(
        book,
        "and age <= 5",
        "and 0 <= age <= self.MAX_AGE_SECONDS"
    )

    # Validate syntax before modifying any files.

    ast.parse(stream)
    ast.parse(book)

    print("PASS: Updated coordinator syntax")
    print("PASS: Updated order book syntax")

    stamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup = ROOT / "backups" / (
        f"stream_optimization_{stamp}"
    )

    backup.mkdir(
        parents=True,
        exist_ok=False
    )

    shutil.copy2(
        coordinator,
        backup / coordinator.name
    )

    shutil.copy2(
        orderbook,
        backup / orderbook.name
    )

    print(f"PASS: Backups created: {backup}")

    try:

        coordinator.write_text(
            stream,
            encoding="utf-8"
        )

        orderbook.write_text(
            book,
            encoding="utf-8"
        )

    except Exception:

        shutil.copy2(
            backup / coordinator.name,
            coordinator
        )

        shutil.copy2(
            backup / orderbook.name,
            orderbook
        )

        raise

    print("PASS: Streaming coordinator updated")
    print("PASS: Live order book updated")

    print("\nOPTIMIZATION SUMMARY")
    print("-" * 65)
    print("Live publication: 250 ms")
    print("Historical recording: 1000 ms")
    print("Status publication: 1000 ms")
    print("Maximum book age: 2 seconds")
    print("Duplicate ticker writes: Reduced")
    print("Trading engine modified: False")
    print("Live trading enabled: False")
    print("\nOPTIMIZATION COMPLETE")


if __name__ == "__main__":
    main()
