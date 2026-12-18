"""Paper ledger. Balances are derived from integer cents inside SQLite transactions."""

import json, math, time
from datetime import datetime
from zoneinfo import ZoneInfo
from email.utils import parsedate_to_datetime
from decimal import Decimal, ROUND_CEILING, ROUND_FLOOR
from threading import Thread, Event
from contextlib import closing

EAST = ZoneInfo("America/New_York")


def cents(v):
    return int((Decimal(str(v)) * 100).to_integral_value(rounding=ROUND_FLOOR))


def fee(n, p, k):
    return int(
        (Decimal(str(k["fee_rate"])) * n * p * (100 - p) / 100).to_integral_value(
            rounding=ROUND_CEILING
        )
    )


TRADE_SQL = """create table trades(ticker text primary key,a text,t integer,side text,n integer,entry real,fee real,expiry integer,closed integer,exit real,pnl real,
qty integer,basis integer,cost integer,paid integer,proceeds integer default 0,realized integer default 0,
before_cash integer,after_cash integer,budget integer,size real,stop real,reason text,exit_reason text,
bid real,depth integer,marked integer,status text,triggered integer default 0,last_book text,used integer default 0)"""


def init(db):
    db.execute(
        "create table if not exists accounts(id integer primary key,created integer,initial integer,settings text)"
    )
    if db.execute("select 1 from accounts").fetchone():
        return
    # One atomic upgrade. Prior trades remain available under their archive name.
    db.execute("alter table trades rename to archived_trades_0")
    db.execute(TRADE_SQL)
    db.execute(
        "create table flows(account integer,t integer,amount integer,reason text)"
    )
    db.execute(
        "create table exits(account integer,t integer,ticker text,n integer,price integer,fee integer,realized integer,reason text)"
    )
    db.execute(
        "create table curve(account integer,t integer,equity integer,adjusted integer,btc integer,eth integer,dd real)"
    )
    db.execute("create index curve_account on curve(account,t)")
    db.execute("create table settings_log(account integer,t integer,settings text)")
    create(db, 5000, {})


def create(db, amount, settings):
    t = int(time.time())
    i = db.execute(
        "insert into accounts(created,initial,settings) values(?,?,?)",
        (t, amount, json.dumps(settings)),
    ).lastrowid
    db.execute("insert into curve values(?,?,?,?,0,0,0)", (i, t, amount, amount))


def account(db):
    return db.execute("select * from accounts order by id desc limit 1").fetchone()


def config(db, base, *, raw=False):
    from src.paper_config import normalize

    a = account(db)
    updated = json.loads(a["settings"])
    out = {**base, **updated, "paper_cash": a["initial"] / 100}
    out["assets"] = {
        sym: {**c, **updated.get("assets", {}).get(sym, {})}
        for sym, c in base["assets"].items()
    }
    # Keep stricter local floors when loading pre-concurrency dashboard saves.
    if "portfolio_pct" not in updated and not raw:
        for sym, cfg in out["assets"].items():
            floor = cfg.get("probability")
            if type(floor) in (int, float) and 0.5 <= floor <= 1:
                cfg["probability"] = max(base["assets"][sym]["probability"], floor)
    return out if raw else normalize(out)


def configure(db, settings, initial, confirmed, reset=False, expected=None):
    if not confirmed:
        raise ValueError("Confirm the financial settings first")
    for key in ("size_pct", "stop_pct", "drawdown_pct"):
        if key in settings and not 0 < settings[key] <= 100:
            raise ValueError("Invalid percentage")
    if not 1 <= initial <= 100000000:
        raise ValueError("Invalid starting balance")
    with db:
        db.execute("begin immediate")
        a = account(db)
        if expected and (a["id"], a["settings"]) != expected:
            raise ValueError("Settings changed. Refresh before saving.")
        if initial != a["initial"] and not reset:
            raise ValueError(
                "Changing starting cash requires a confirmed archive and reset"
            )
        if reset:
            if db.execute("select 1 from trades where qty>0").fetchone():
                raise ValueError("Close or settle positions first")
            db.execute(f"alter table trades rename to archived_trades_{a['id']}")
            db.execute(TRADE_SQL)
            create(db, initial, settings)
            db.execute("update control set halt=1")
        else:
            db.execute(
                "update accounts set settings=? where id=?",
                (json.dumps(settings, allow_nan=False), a["id"]),
            )
        db.execute(
            "insert into settings_log values(?,?,?)",
            (account(db)["id"], int(time.time()), json.dumps(settings)),
        )


def state(db, k, now):
    a = account(db)
    flows = db.execute(
        "select coalesce(sum(amount),0) from flows where account=?", (a["id"],)
    ).fetchone()[0]
    rows = db.execute("select * from trades order by closed desc,rowid desc").fetchall()
    initial = a["initial"]
    cash = initial + flows + sum(r["proceeds"] - r["paid"] - r["cost"] for r in rows)
    exposure = sum(r["basis"] for r in rows)
    opened = [r for r in rows if r["qty"]]
    pnl = {"BTC": 0, "ETH": 0}
    marks = {}
    for r in rows:
        value = 0
        if r["qty"]:
            value = (
                round(r["bid"] * 100 * r["qty"])
                if r["bid"] is not None
                and r["depth"] >= r["qty"]
                and 0 <= now - r["marked"] <= k["max_age"]
                and now < r["expiry"]
                else None
            )
            marks[r["ticker"]] = value
        if value is None:
            pnl[r["a"]] = None
        elif pnl[r["a"]] is not None:
            pnl[r["a"]] += r["realized"] + value - r["basis"]
    value = sum(marks.values()) if None not in marks.values() else None
    equity = cash + value if value is not None else None
    peak, high, worst = db.execute(
        "select max(adjusted),max(equity),max(dd) from curve where account=?",
        (a["id"],),
    ).fetchone()
    adjusted = None if equity is None else equity - flows
    dd = None if adjusted is None else max(0, 1 - adjusted / peak)
    base = cash if k["compound"] else initial
    budget = min(cash, int(Decimal(base) * Decimal(str(k["size_pct"])) / 100))
    return dict(
        id=a["id"],
        created=a["created"],
        initial=initial,
        cash=cash,
        flows=flows,
        equity=equity,
        adjusted=adjusted,
        dd=dd,
        peak=peak,
        high=high,
        worst=worst,
        rows=rows,
        opened=opened,
        exposure=exposure,
        budget=budget,
        marks=marks,
        pnl=pnl,
        value=value,
        fees=sum(r["paid"] for r in rows),
        realized=sum(r["realized"] for r in rows),
        turnover=sum(r["cost"] for r in rows),
    )


def record(db, k, now):
    s = state(db, k, now)
    if s["equity"] is None:
        return
    values = (s["equity"], s["adjusted"], s["pnl"]["BTC"], s["pnl"]["ETH"])
    last = db.execute(
        "select equity,adjusted,btc,eth from curve where account=? order by rowid desc limit 1",
        (s["id"],),
    ).fetchone()
    if tuple(last) != values:
        db.execute(
            "insert into curve values(?,?,?,?,?,?,?)", (s["id"], now, *values, s["dd"])
        )


def adjust(db, k, amount, reason, confirmed):
    if (
        not confirmed
        or not amount
        or reason not in ("Deposit", "Withdrawal", "Adjustment")
    ):
        raise ValueError("Confirm a nonzero cash change")
    if (reason == "Deposit" and amount < 0) or (reason == "Withdrawal" and amount > 0):
        raise ValueError("Check cash flow direction")
    with db:
        db.execute("begin immediate")
        now = int(time.time())
        s = state(db, k, now)
        if s["cash"] + amount < 0 or s["opened"]:
            raise ValueError("Cash unavailable or open positions remain")
        db.execute("insert into flows values(?,?,?,?)", (s["id"], now, amount, reason))
        record(db, k, now)


def limits(s, k):
    def fraction(key):
        return int(Decimal(s["equity"] or 0) * Decimal(str(k[key])) / 100)

    total = fraction("portfolio_pct")
    if "exposure" in k:
        total = min(total, cents(k["exposure"]))
    return total, fraction("asset_pct"), fraction("correlated_pct")


def linked(x, r):
    if r["a"] == x["asset"]:
        return False
    cross = x.get("cross", {})
    samples = [cross.get(key) for key in ("correlation", "recent")]
    # Unknown correlation is treated as joint loss risk.
    return any(
        v is None
        or not math.isfinite(v)
        or (v if x["side"] == r["side"] else -v) >= 0.7
        for v in samples
    )


def size(db, x, k, now, slots=1):
    s = state(db, k, now)
    x.update(
        cash_before=s["cash"] / 100,
        budget=s["budget"] / 100,
        exposure=s["exposure"] / 100,
    )
    if db.execute("select 1 from trades where ticker=?", (x["ticker"],)).fetchone():
        return "Duplicate"
    if s["dd"] is None:
        return "Missing executable position mark"
    if s["dd"] >= k["drawdown_pct"] / 100:
        return "Drawdown"
    if len(s["opened"]) >= k["max_positions"]:
        return "Position limit"
    if any(r["triggered"] for r in s["opened"]):
        return "Exit pending"
    day = int(
        datetime.fromtimestamp(now, EAST)
        .replace(hour=0, minute=0, second=0, microsecond=0)
        .timestamp()
    )
    daily = db.execute(
        "select coalesce(sum(realized),0) from exits where account=? and t>=?",
        (s["id"], day),
    ).fetchone()[0]
    if sum(r["t"] >= day for r in s["rows"]) >= k["daily_orders"]:
        return "Activity cap"
    closed = [r for r in s["rows"] if r["closed"]]
    streak = k["loss_streak"]
    if len(closed) >= streak and all(r["realized"] < 0 for r in closed[:streak]):
        return "Loss streak"
    same = [r for r in s["opened"] if r["a"] == x["asset"]]
    if len(same) >= k["max_per_asset"]:
        return "Asset position limit"
    if any(r["side"] != x["side"] for r in same):
        return "Conflicting position"
    total, asset, joint = limits(s, k)
    cap = min(
        s["budget"],
        total - s["exposure"],
        s["cash"],
        asset - sum(r["basis"] for r in same),
    )
    if any(linked(x, r) for r in s["opened"]):
        cap = min(cap, joint - s["exposure"])
        if cap <= 0:
            return "Correlated exposure"
    x["remaining_cap"] = cap / 100
    losses = (
        min(
            cents(k["daily_loss"]) + daily,
            cents(k["total_loss"]) + s["realized"],
            s["initial"]
            + s["realized"]
            - math.ceil(s["peak"] * (1 - k["drawdown_pct"] / 100) - 1e-8),
        )
        - s["exposure"]
    )
    p = math.ceil(x["price"] * 100 - 1e-8)
    if not 0 < p < 100:
        return "Invalid entry"
    # Reserve a fair share for other candidates without increasing any limit.
    if slots > 1 and min(total - s["exposure"], losses) // slots >= p + fee(1, p, k):
        cap = min(cap, min(total - s["exposure"], losses) // slots)
    maximum = min(int(x[x["side"] + "Depth"]), min(cap, losses) // p)
    for n in range(maximum, 0, -1):
        charge = fee(n, p, k)
        if "UP" in x and "DOWN" in x:
            other = "DOWN" if x["side"] == "UP" else "UP"
            bid = round(1 - x[other], 6)
            if (
                not 0 < bid < 1
                or n > x[other + "Depth"]
                or bid * 100 <= p * (1 - k["stop_pct"] / 100)
            ):
                continue
            # Enforce caps on projected equity after crossing the book too.
            projected = s["equity"] - n * p - charge + round(bid * 100 * n)
            t, a, j = limits({"equity": projected}, k)
            cost = n * p + charge
            if (
                cost + s["exposure"] > t
                or cost + sum(r["basis"] for r in same) > a
                or (any(linked(x, r) for r in s["opened"]) and cost + s["exposure"] > j)
            ):
                continue
        if n * p + charge > min(cap, losses):
            continue
        q = x["prob"] if x["side"] == "UP" else 1 - x["prob"]
        edge = q - (n * p + charge) / 100 / n
        cfg = k["assets"][x["asset"]]
        if q < cfg["probability"] or edge <= 0 or edge < cfg["edge"]:
            return "Insufficient net edge"
        x.update(n=n, price=p / 100, fee=charge / 100, edge=edge)
        return None
    return "Budget" if cap <= losses else "Loss budget"


def enter(db, a, x, k, now):
    n = x["n"]
    cost = round(n * x["price"] * 100)
    fee_paid = round(x["fee"] * 100)
    confidence = x["prob"] if x["side"] == "UP" else 1 - x["prob"]
    reason = f"{x['side']} confidence {confidence:.1%} · {x.get('model','Forecast')} · UP {x['prob']:.1%} · edge {x['edge']:.2%} · {x['regime']}"
    db.execute(
        """insert into trades(ticker,a,t,side,n,entry,fee,expiry,qty,basis,cost,paid,before_cash,budget,size,stop,reason,status)
    values(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,'Awaiting book')""",
        (
            x["ticker"],
            a,
            now,
            x["side"],
            n,
            x["price"],
            x["fee"],
            x["end"],
            n,
            cost + fee_paid,
            cost,
            fee_paid,
            round(x["cash_before"] * 100),
            round(x["budget"] * 100),
            k["size_pct"],
            k["stop_pct"],
            reason,
        ),
    )
    if "UP" in x and "DOWN" in x:
        other = "DOWN" if x["side"] == "UP" else "UP"
        db.execute(
            "update trades set bid=?,depth=?,marked=?,status='Entry book' where ticker=?",
            (round(1 - x[other], 6), x[other + "Depth"], x["quoted"], x["ticker"]),
        )
        record(db, k, now)


def close_part(db, r, n, price, charge, reason, now, k):
    left = r["qty"] - n
    basis_left = r["basis"] * left // r["qty"]
    gain = n * price - charge - (r["basis"] - basis_left)
    proceeds = r["proceeds"] + n * price
    realized = r["realized"] + gain
    paid = r["paid"] + charge
    db.execute(
        "insert into exits values(?,?,?,?,?,?,?,?)",
        (account(db)["id"], now, r["ticker"], n, price, charge, gain, reason),
    )
    db.execute(
        """update trades set qty=?,basis=?,proceeds=?,paid=?,fee=?,realized=?,exit_reason=?,status=?,closed=?,exit=?,pnl=? where ticker=?""",
        (
            left,
            basis_left,
            proceeds,
            paid,
            paid / 100,
            realized,
            reason,
            "Stop pending" if left else "Closed",
            None if left else now,
            None if left else proceeds / (100 * r["n"]),
            None if left else realized / 100,
            r["ticker"],
        ),
    )
    if not left:
        db.execute(
            "update trades set after_cash=? where ticker=?",
            (state(db, k, now)["cash"], r["ticker"]),
        )
    record(db, k, now)


def settle(db, ticker, up, now, k):
    r = db.execute(
        "select * from trades where ticker=? and qty>0", (ticker,)
    ).fetchone()
    if not r or now < r["expiry"]:
        return
    won = (r["side"] == "UP") == bool(up)
    close_part(
        db,
        r,
        r["qty"],
        100 if won else 0,
        0,
        "Successful settlement" if won else "Unsuccessful settlement",
        now,
        k,
    )


def request_exit(db, ticker, reason):
    if reason not in ("Emergency exit", "Risk Manager exit", "Strategy exit"):
        raise ValueError("Invalid exit reason")
    with db:
        db.execute(
            "update trades set triggered=1,exit_reason=?,status='Exit requested' where ticker=? and qty>0 and triggered=0",
            (reason, ticker),
        )


def mark(db, ticker, book, quoted, now, k):
    with db:
        db.execute("begin immediate")
        if now is None:
            now = time.time()
            k = config(db, k)
        r = db.execute(
            "select * from trades where ticker=? and qty>0", (ticker,)
        ).fetchone()
        if not r or (r["marked"] is not None and quoted <= r["marked"]):
            return
        if now >= r["expiry"] or not 0 <= now - quoted <= min(5, k["max_age"]):
            db.execute(
                "update trades set bid=NULL,status=? where ticker=?",
                ("Awaiting settlement" if now >= r["expiry"] else "Stale book", ticker),
            )
            return
        bids = book.get("yes_dollars" if r["side"] == "UP" else "no_dollars", [])
        levels = [
            (float(p), int(float(n)))
            for p, n in bids
            if 0 < float(p) < 1 and math.isfinite(float(n)) and float(n) >= 1
        ]
        if not levels:
            db.execute(
                "update trades set bid=NULL,status='No executable bid',marked=? where ticker=?",
                (quoted, ticker),
            )
            return
        bid, depth = max(levels)
        key = str(bid)
        used = r["used"] if key == r["last_book"] else 0
        available = max(0, depth - used)
        triggered = (
            r["triggered"]
            or bid * 100 * r["n"] <= r["cost"] * (1 - r["stop"] / 100) + 1e-8
        )
        status = "Exit pending" if triggered else "Monitoring"
        db.execute(
            "update trades set bid=?,depth=?,marked=?,status=?,triggered=?,last_book=?,used=? where ticker=?",
            (bid, available, quoted, status, int(triggered), key, used, ticker),
        )
        if triggered and available:
            n = min(available, r["qty"])
            price = math.floor((bid - k["slippage"]) * 100 + 1e-8)
            if price <= 0 or price > bid * 100 + 1e-8:
                db.execute(
                    "update trades set status='Unfilled after slippage' where ticker=?",
                    (ticker,),
                )
            else:
                db.execute(
                    "update trades set used=?,depth=? where ticker=?",
                    (used + n, available - n, ticker),
                )
                close_part(
                    db,
                    r,
                    n,
                    price,
                    fee(n, price, k),
                    r["exit_reason"] or "Stop-loss",
                    now,
                    k,
                )
                return
        record(db, k, now)


class Monitor:
    def __init__(self, connect, load):
        self.connect = connect
        self.load = load
        self.last_scan = None
        self.stop = Event()
        self.thread = Thread(target=self.run, daemon=True, name="paper-stop")

    def run(self):
        import requests
        from src.kalshi_client import KalshiClient

        with closing(
            self.connect(initialize=False)
        ) as db, requests.Session() as session:
            while not self.stop.is_set():
                try:
                    k = config(db, self.load())
                    for row in db.execute(
                        "select ticker,expiry from trades where qty>0"
                    ).fetchall():
                        ticker = row["ticker"]
                        t = time.time()
                        book = {}
                        if t < row["expiry"]:
                            try:
                                response = session.get(
                                    f"{KalshiClient.BASE_URL}/markets/{ticker}/orderbook",
                                    timeout=3,
                                    headers={"Cache-Control": "no-cache"},
                                    allow_redirects=False,
                                )
                                response.raise_for_status()
                                stamp = parsedate_to_datetime(
                                    response.headers["Date"]
                                ).timestamp()
                                if (
                                    response.status_code == 200
                                    and -2 <= time.time() - stamp <= 5
                                    and int(response.headers.get("Age", 0)) <= 5
                                ):
                                    book = response.json()["orderbook_fp"]
                            except Exception:
                                pass
                        mark(db, ticker, book, t, None, k)
                    self.last_scan = time.time()
                except Exception as exc:
                    print("Stop monitor:", type(exc).__name__, flush=True)
                self.stop.wait(2)

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(8)
