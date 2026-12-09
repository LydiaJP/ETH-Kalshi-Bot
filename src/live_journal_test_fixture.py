"""Build an isolated test database using the archived production schema."""
import re
import sqlite3
from contextlib import closing
from pathlib import Path


def initialize_test_journal(path):
    schema = (Path(__file__).resolve().parents[1] / "live_schema.txt").read_text(encoding="utf-8-sig")
    statements = [
        block.strip().removesuffix(";") + ";"
        for block in re.split(r"(?m)^--- (?:index|table): .*?$", schema)
        if block.strip()
    ]
    with closing(sqlite3.connect(path)) as db:
        for statement in sorted(statements, key=lambda item: not item.startswith("CREATE TABLE")):
            db.execute(statement)
        db.execute("INSERT INTO live_safety VALUES (1, 1, 'TEST_FIXTURE')")
        db.commit()
