from contextlib import contextmanager
from pathlib import Path

from src.trading_control import TradingControl


def authorize_test_database(db):
    path = Path(db.path).resolve()

    # Never authorize a production database.
    if not any(part.lower().startswith("tmp") for part in path.parts[:-1]):
        raise RuntimeError("Test authorization requires a temporary database.")

    control_path = path.parent / (path.stem + "_test_control.db")

    control = TradingControl(control_path)
    control.update("START")

    db.trading_control = control

    return control


@contextmanager
def authorized_test_transaction(db):
    control = authorize_test_database(db)

    with control.entry_guard():
        db._entry_authorized = True

        try:
            with db.transaction() as connection:
                yield connection
        finally:
            db._entry_authorized = False
