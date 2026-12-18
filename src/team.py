"""Local, simulated fills only. Run from repository root."""

import json, sqlite3, time, math, re
from pathlib import Path
from datetime import datetime
from email.utils import parsedate_to_datetime
from xml.etree import ElementTree
import requests
import pandas as pd
from src.kalshi_client import KalshiClient
from src.intelligence import probabilities
from src import wallet, paper_config
from src.team_eth import EthProducer, validate_live, diagnose

ROOT = Path("data/team")


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (ValueError, OSError):
        return {}


def stamp(s):
    d = datetime.fromisoformat(s)
    if d.tzinfo is None:
        raise ValueError("timezone missing")
    return int(d.timestamp())


def connect(path=ROOT, *, initialize=True):
    """Return a thread-bound connection. The caller owns and closes it."""
    path.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path / "team.db", timeout=10)
    db.row_factory = sqlite3.Row
    if not initialize:
        return db
    try:
        # WAL persists on disk. Refresh-only connections skip all schema writes.
        if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            db.execute("PRAGMA journal_mode=WAL").fetchone()
        with db:
            db.executescript("""
 begin immediate;
 create table if not exists journal(t integer,a text,payload text);
 create table if not exists trades(ticker text primary key,a text,t integer,side text,n integer,entry real,fee real,expiry integer,closed integer,exit real,pnl real);
 create table if not exists outcomes(ticker text primary key,result integer,known integer);
 create table if not exists feed_status(source text primary key,checked integer,detail text);
 create table if not exists news(id text primary key,published integer,seen integer,source text,title text,assets text,category text,sentiment text);
 create table if not exists candles(a text,t integer,l real,h real,o real,c real,v real,primary key(a,t));
 create table if not exists control(id integer primary key,halt integer);
 insert or ignore into control values(1,0);
 """)
            wallet.init(db)
    except BaseException:
        db.close()
        raise
    return db


def candles(db, a):
    boundary = int(time.time()) // 60 * 60
    r = requests.get(
        f"https://api.exchange.coinbase.com/products/{a}-USD/candles",
        params={"granularity": 60, "start": boundary - 7200, "end": boundary},
        timeout=6,
    )
    r.raise_for_status()
    now = int(time.time()) // 60 * 60
    rows = sorted(x for x in r.json() if x[0] < now)
    if [x[0] for x in rows[-60:]] != list(range(now - 3600, now, 60)):
        raise ValueError("Missing or stale candles")
    for t, l, h, o, c, v in rows:
        if (
            not all(map(math.isfinite, (l, h, o, c, v)))
            or not 0 < l <= min(o, c) <= max(o, c) <= h
            or v < 0
        ):
            raise ValueError("Invalid OHLCV")
    with db:
        db.executemany(
            "insert or ignore into candles values(?,?,?,?,?,?,?)",
            [(a, *x) for x in rows],
        )
    return pd.DataFrame(rows[-60:], columns=list("tlhocv")).set_index("t")


def technical(f):
    c = f.c
    d = c.diff().tail(14)
    ema = lambda n: c.ewm(span=n, adjust=False).mean().iloc[-1]
    vol = c.pct_change().tail(15).std()
    m = c.iloc[-1] / c.iloc[-16] - 1
    regime = (
        "Unusual"
        if abs(m) > 0.03
        else (
            "High volatility"
            if vol > 0.004
            else (
                "Low volatility"
                if vol < 0.0002
                else (
                    "Strong uptrend"
                    if m > 0.005
                    else "Strong downtrend" if m < -0.005 else "Sideways"
                )
            )
        )
    )
    return dict(
        spot=c.iloc[-1],
        bar=int(f.index[-1]),
        regime=regime,
        momentum=m,
        volatility=vol,
        RSI=100 * d.clip(lower=0).sum() / d.abs().sum() if d.abs().sum() else 50,
        MACD=ema(12) - ema(26),
        EMA20=ema(20),
        support=f.l.min(),
        resistance=f.h.max(),
        volume=f.v.iloc[-1],
        candle=(
            "Doji"
            if abs(c.iloc[-1] - f.o.iloc[-1]) <= 0.1 * (f.h.iloc[-1] - f.l.iloc[-1])
            else "Bullish" if c.iloc[-1] > f.o.iloc[-1] else "Bearish"
        ),
        direction="UP" if m > 0 else "DOWN" if m < 0 else "FLAT",
        strength=min(1, abs(m) / (vol * math.sqrt(15) + 1e-10)),
    )


def headlines(source, url):
    urls = [url]
    if source == "CoinDesk":
        urls.insert(0, url + "?outputType=xml")
        urls.append(
            "https://news.google.com/rss/search?q=site%3Acoindesk.com&hl=en-US&gl=US&ceid=US%3Aen"
        )
    if source.startswith("BLS"):
        urls.append(url.replace("www.bls.gov", "bls.gov"))
    problem = "No valid dated headlines"
    limited = False
    for endpoint in urls:
        if limited and "news.google.com" not in endpoint:
            continue
        try:
            r = requests.get(
                endpoint,
                timeout=5,
                headers=(
                    {}
                    if source == "CoinDesk"
                    else {
                        "User-Agent": "PaperTeamRSS/1.0",
                        "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
                    }
                ),
            )
            r.raise_for_status()
            root = ElementTree.fromstring(r.content)
            rows = []
            for i in root.findall(".//{*}item") + root.findall(".//{*}entry"):
                title = (i.findtext("{*}title") or "").strip()
                when = next(
                    (
                        i.findtext("{*}" + tag)
                        for tag in ("published", "pubDate", "date", "updated")
                        if i.findtext("{*}" + tag)
                    ),
                    None,
                )
                if not title or not when:
                    continue
                try:
                    try:
                        date = datetime.fromisoformat(when.strip())
                    except ValueError:
                        date = parsedate_to_datetime(when.strip())
                    if date.tzinfo and date.timestamp() <= time.time():
                        rows.append((title, int(date.timestamp())))
                except (TypeError, ValueError, OverflowError):
                    continue
            if "news.google.com" in endpoint:
                rows = [
                    (re.sub(r" - CoinDesk$", "", t, flags=re.I), p)
                    for t, p in rows
                    if t.lower().endswith(" - coindesk")
                ]
            if rows:
                return rows, (
                    "Google News index" if "news.google.com" in endpoint else "direct"
                )
        except requests.HTTPError as exc:
            problem = (
                f"HTTP {exc.response.status_code}"
                if exc.response is not None
                else "HTTP error"
            )
            if problem == "HTTP 429":
                limited = True
        except (requests.RequestException, ElementTree.ParseError, ValueError) as exc:
            problem = type(exc).__name__
    raise ValueError(problem)


def news(db):
    errors = []
    for source, url in [
        ("Fed", "https://www.federalreserve.gov/feeds/press_all.xml"),
        ("ECB", "https://www.ecb.europa.eu/rss/press.html"),
        ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
        ("BLS", "https://www.bls.gov/feed/bls_latest.rss"),
        ("SEC", "https://www.sec.gov/news/pressreleases.rss"),
        ("BLS CPI", "https://www.bls.gov/feed/cpi.rss"),
        ("BLS jobs", "https://www.bls.gov/feed/empsit.rss"),
        ("Cointelegraph", "https://cointelegraph.com/rss"),
        ("Fed monetary", "https://www.federalreserve.gov/feeds/press_monetary.xml"),
    ]:
        if source == "Cointelegraph" and "CoinDesk" not in errors:
            continue
        if source == "Fed monetary" and "Fed" not in errors:
            continue
        try:
            entries, origin = headlines(source, url)
            valid = 0
            for title, pub in entries:
                key = re.sub("[^a-z0-9]", "", title.lower())
                if not key or pub > time.time():
                    continue
                if (
                    source.startswith("BLS")
                    and db.execute(
                        "select 1 from news where id=? and published<>?", (key, pub)
                    ).fetchone()
                ):
                    key = f"{pub}-{key}"
                valid += 1
                match = lambda pattern: bool(re.search(pattern, title, re.I))
                assets = (
                    " ".join(
                        a
                        for a, p in [
                            ("BTC", r"bitcoin|\bbtc\b"),
                            ("ETH", r"ethereum|\beth\b"),
                        ]
                        if match(p)
                    )
                    or "BTC ETH"
                )
                cat = next(
                    (
                        k
                        for k, p in [
                            ("Commentary", "opinion|analysis|why "),
                            ("Security", "hack|exploit|breach"),
                            ("ETF", "etf"),
                            (
                                "Macro",
                                r"inflation|interest rate|fed\b|gdp|war|payroll|monetary|cpi",
                            ),
                            ("Regulation", "sec |regulat|lawsuit"),
                            ("Exchange", "coinbase|binance"),
                            (
                                "Institutional",
                                "treasury|institutional|blackrock|fidelity",
                            ),
                            ("Protocol", "fork|upgrade"),
                        ]
                        if match(p)
                    ),
                    source,
                )
                tone = (
                    "Bearish"
                    if match("hack|crash|falls|ban |drops")
                    else (
                        "Bullish" if match("approv|rallies|gains|surges") else "Neutral"
                    )
                )
                with db:
                    db.execute(
                        "insert or ignore into news values(?,?,?,?,?,?,?,?)",
                        (key, pub, int(time.time()), source, title, assets, cat, tone),
                    )
            if not valid:
                raise ValueError("Empty feed")
            detail = f"{valid} dated items via {origin}"
        except Exception as exc:
            errors.append(source)
            detail = str(exc)[:70] if type(exc) == ValueError else type(exc).__name__
        with db:
            db.execute(
                "insert or replace into feed_status values(?,?,?)",
                (source, int(time.time()), detail),
            )
    return errors


def reactions(db, a, event, now):
    base = event["published"] // 60 * 60
    prices = dict(
        db.execute(
            "select t,c from candles where a=? and t between ? and ? and t+60<=?",
            (a, base - 60, base + 3600, now),
        )
    )
    if base - 60 not in prices:
        return {}
    return {
        str(n): prices[base + n * 60] / prices[base - 60] - 1
        for n in (1, 5, 15, 60)
        if base + n * 60 in prices
    }


def inspect_market(client, a, c, out):
    client.SERIES_TICKER = c["series"]
    markets = client.get_open_markets()
    now = time.time()
    active = [
        x
        for x in markets
        if x["status"] == "active"
        and stamp(x["open_time"]) <= now < stamp(x["close_time"])
    ]
    if len(active) > 1:
        if a == "BTC":
            if Path("data/team/BTC/minute/current.json").exists():
                active = sorted(
                    active, key=lambda m: (stamp(m["close_time"]), m["ticker"])
                )[:1]
            else:
                ticker = read(c["prediction"]).get("ticker")
                active = [m for m in active if m["ticker"] == ticker]
        else:
            active = sorted(
                active,
                key=lambda m: (
                    m["ticker"] in c.get("seen", ()),
                    stamp(m["close_time"]),
                    m["ticker"],
                ),
            )[:1]
    if len(active) != 1:
        raise ValueError("No unique active market")
    x = active[0]
    ticker = x["ticker"]
    start, end = map(stamp, (x["open_time"], x["close_time"]))
    if (
        not ticker.startswith(c["series"] + "-")
        or end - start != 900
        or x["market_type"] != "binary"
    ):
        raise ValueError("Unexpected contract")
    out.update(
        ticker=ticker,
        start=start,
        end=end,
        next=min(
            (stamp(y["open_time"]) for y in markets if stamp(y["open_time"]) >= end),
            default=None,
        ),
    )
    before = int(time.time())
    book = client.get("/markets/" + ticker + "/orderbook")["orderbook_fp"]
    for side, key in [("UP", "no_dollars"), ("DOWN", "yes_dollars")]:
        levels = book.get(key) if isinstance(book, dict) else None
        if not levels:
            raise ValueError(
                f"Waiting for {side} ask on {ticker} (empty order book side)"
            )
        bid, size = max((float(b), float(q)) for b, q in levels)
        if not 0 < bid < 1 or not math.isfinite(size) or size <= 0:
            raise ValueError("Bad depth")
        out[side] = round(1 - bid, 6)
        out[side + "Depth"] = int(size)
    out.update(spread=round(out["UP"] + out["DOWN"] - 1, 6), quoted=before)


def forecast(a, c, x, now, limits, producer=None, db=None):
    if a == "ETH":
        if producer is None:
            raise ValueError("ETH V4 producer is not running")
        p, reason = producer.snapshot()
        if p is None:
            raise ValueError(reason)
        validate_live(p, x, now, limits["prediction_age"])
        x.update(
            methods=probabilities(p),
            complete=p.get("missing_features") == 0,
            max_quote_age=limits["max_age"],
            observation=stamp(p["decision_time"]),
            source=p["source"],
            received=stamp(p["kalshi_received_at"]),
        )
    elif (
        a == "BTC"
        and db is not None
        and Path("data/team/BTC/minute/current.json").exists()
    ):
        from src.btc_live import predict

        p = predict(db, x, now)
    else:
        p = read(c["prediction"])
        if not p or p.get("ticker") != x["ticker"]:
            raise ValueError("No matching model output")
        if not (
            p.get("ready") is True
            and p.get("prediction_parity_passed") is True
            and p.get("live_trading_enabled") is False
            and p.get("mode") == "paper"
            and p.get("asset", "ETH") == a
            and p.get("missing_features") == 0
            and stamp(p["contract_start"]) == x["start"]
            and stamp(p["contract_end"]) == x["end"]
            and x["start"] <= stamp(p["decision_time"]) <= stamp(p["timestamp"]) <= now
            and now - stamp(p["timestamp"]) <= limits["prediction_age"]
            and 0 <= now - stamp(p["kalshi_received_at"]) <= limits["prediction_age"]
        ):
            raise ValueError("Prediction failed quality checks")
    prob = float(p["probability_selected"])
    if not 0 < prob < 1:
        raise ValueError("Invalid probability")
    x.update(prob=prob, model=p["selected_model"], predicted=stamp(p["timestamp"]))
    if p.get("missing_features") != 0:
        raise ValueError(
            f"V4 paper entry blocked: {p.get('missing_features')} missing inputs {p.get('missing_names',[])[:4]}"
        )
    if not (0.5 <= c["probability"] <= 1 and 0 <= c["edge"] <= 1):
        raise ValueError("Invalid thresholds")
    n = 1  # Screen a single unit. Wallet sizes the actual fill under a write lock.
    choices = []
    for side, q in [("UP", prob), ("DOWN", 1 - prob)]:
        price = x[side] + limits["slippage"]
        fee = math.ceil(100 * limits["fee_rate"] * n * price * (1 - price)) / 100
        choices.append((q - price - fee / n, side, q, price, fee))
    edge, side, q, price, fee = max(choices)
    x.update(edge=edge, side=side, price=price, fee=fee, n=n)
    if q < c["probability"] or edge < c["edge"]:
        raise ValueError("Insufficient probability or net edge")
    if x.get("news", {}).get("category") == "Security":
        raise ValueError("Recent security headline • review")
    if x.get("direction") not in (None, side, "FLAT") and x.get("strength", 0) > 0.85:
        raise ValueError("Strong technical disagreement")
    if "Settlement" in x.get("warnings", []):
        raise ValueError("Settlement sync unavailable")
    x["chief"] = True


def veto(db, x, k, now, slots=1):
    if db.execute("select halt from control").fetchone()[0]:
        return "Emergency stop"
    problem = next(paper_config.errors(k), None)
    if problem:
        return "Invalid risk configuration — " + problem
    if x.get("chief") is not True:
        return x.get("error", "No approval")
    if not (
        0 <= now - x["quoted"] <= k["max_age"]
        and 0 <= now - x["predicted"] <= k["prediction_age"]
        and 60 <= now - x["bar"] < 120
        and x["start"] <= now < x["end"] - k["min_seconds"]
    ):
        return "Stale or closing"
    if x.get("source") == "btc_minute" and (
        x.get("shadow") is not False or x.get("observation") != now // 60 * 60
    ):
        return "BTC observation expired or shadow only"
    if x.get("source") == "btc_minute":
        current = read("data/team/BTC/minute/current.json")
        if current.get("paper") is not True or current.get("run") != x.get("run"):
            return "BTC mode or model changed"
    if x.get("source") == "live_v4" and (
        x["observation"] != (now - 10) // 60 * 60
        or now - x["received"] > k["prediction_age"]
    ):
        return "ETH observation expired before execution"
    if not 0 <= x["spread"] <= k["max_spread"] or x["regime"] == "Unusual":
        return "Market conditions"
    if not 0 < x.get("prob", 0) < 1 or x.get("side") not in ("UP", "DOWN"):
        return "Invalid probability"
    if (
        not x["ticker"].startswith(k["assets"][x["asset"]]["series"] + "-")
        or x["end"] - x["start"] != 900
    ):
        return "Contract mismatch"
    n = x["n"]
    if (
        type(n) != int
        or not 0 < n <= x[x["side"] + "Depth"]
        or not 0 < x["price"] < 1
        or not 0 <= x["fee"] < 1
    ):
        return "Size or depth"
    if x["side"] in x:
        x["price"] = x[x["side"]] + k["slippage"]
    if not k["assets"][x["asset"]]["enabled"]:
        return "Disabled"
    return wallet.size(db, x, k, now, slots)


def decide(db, items, k, now):
    with db:
        db.execute("begin immediate")
        now = max(now, int(time.time()))
        k = wallet.config(db, k)
        summary = wallet.state(db, k, now) if not any(paper_config.errors(k)) else None

        def rank(item):
            x = item[1]
            # Estimated net return per dollar at risk, discounted for spread.
            return x.get("edge", -1) / max(
                0.01, x.get("price", 1) + x.get("fee", 0) + x.get("spread", 0)
            )

        pending = sum(x.get("chief") is True for x in items.values())
        for a, x in sorted(items.items(), key=rank, reverse=True):
            x.update(asset=a, account=wallet.account(db)["id"])
            if summary:
                x.update(
                    cash_before=summary["cash"] / 100,
                    budget=summary["budget"] / 100,
                    exposure=summary["exposure"] / 100,
                )
            if not math.isfinite(x.get("prob", 0)):
                x.pop("prob")
                x["chief"] = False
                x["error"] = "Invalid probability"
            slots = (
                min(pending, k["max_positions"] - len(summary["opened"]))
                if summary
                else 1
            )
            reason = veto(db, x, k, now, slots)
            pending -= int(x.get("chief") is True)
            x["risk"] = reason or "Approved"
            x["decision"] = "NO TRADE"
            if not reason:
                wallet.enter(db, a, x, k, now)
                x["decision"] = "Paper " + x["side"]
                summary = wallet.state(db, k, now)
            db.execute(
                "insert into journal values(?,?,?)",
                (now, a, json.dumps(x, allow_nan=False)),
            )


def settle(db, client, k=None):
    k = wallet.config(db, k or read(Path(__file__).resolve().parents[1] / "team.json"))
    for (ticker,) in db.execute(
        """select distinct json_extract(payload,'$.ticker') from journal where json_extract(payload,'$.end')<=? and json_extract(payload,'$.RSI') is not null except select ticker from outcomes""",
        (time.time(),),
    ).fetchall():
        m = client.get_market(ticker)
        if (
            m.get("ticker") != ticker
            or m.get("status") != "finalized"
            or m.get("result") not in ("yes", "no")
        ):
            continue
        up = int(m["result"] == "yes")
        now = int(time.time())
        with db:
            db.execute(
                "insert or ignore into outcomes values(?,?,?)", (ticker, up, now)
            )
            wallet.settle(db, ticker, up, now, k)


def cycle(db, k, errors, producer=None, monitor=None):
    client = KalshiClient()
    items = {}
    returns = {}
    try:
        settle(db, client, k)
    except Exception:
        errors = errors + ["Settlement"]
    for a, c in k["assets"].items():
        x = items[a] = {"warnings": errors}
        if a == "ETH":
            x["retry_version"] = 1
        if not c["enabled"]:
            x["error"] = "Disabled"
            continue
        try:
            if a == "ETH":
                seen = frozenset(
                    row[0]
                    for row in db.execute(
                        "select ticker from trades where a='ETH' and expiry>?",
                        (time.time(),),
                    )
                )
                c = dict(c, seen=seen)
                if producer is not None:
                    producer.seen = seen
            inspect_market(client, a, c, x)
            f = candles(db, a)
            returns[a] = f.c.pct_change()
            x.update(technical(f))
            now = int(time.time())
            e = db.execute(
                "select * from news where assets like ? and published>? and seen<=? order by published desc limit 1",
                ("%" + a + "%", now - 900, now),
            ).fetchone()
            if k["news_enabled"] and e and e["source"] not in errors:
                x["news"] = dict(e)
                peers = db.execute(
                    "select * from news where category=? and seen<? and published<? and assets like ? order by published desc limit 50",
                    (e["category"], e["seen"], e["published"], "%" + a + "%"),
                ).fetchall()
                history = pd.DataFrame([reactions(db, a, p, e["seen"]) for p in peers])
                x["historical_mean"] = history.mean().dropna().to_dict()
                x["samples"] = history.count().to_dict()
            x.update(
                max_quote_age=k["max_age"],
                forecast_age=k["prediction_age"],
                fee_rate=k["fee_rate"],
                slippage=k["slippage"],
                max_spread=k["max_spread"],
                min_seconds=k["min_seconds"],
            )
            forecast(a, c, x, int(time.time()), k, producer, db)
        except Exception as exc:
            x["error"] = str(exc) if type(exc) == ValueError else type(exc).__name__
    if {"ETH", "BTC"} <= returns.keys():
        b, e = returns["BTC"], returns["ETH"]
        for x in items.values():
            x["cross"] = {
                key: float(v)
                for key, v in dict(
                    correlation=b.corr(e),
                    recent=b.tail(15).corr(e),
                    BTC_leads=b.shift().corr(e),
                    ETH_leads=e.shift().corr(b),
                    divergence=b.tail(5).sum() - e.tail(5).sum(),
                ).items()
                if math.isfinite(v)
            }
    if monitor is not None:
        for item in items.values():
            item["stop_scan"] = monitor.last_scan
            item["worker_started"] = monitor.started
    decide(db, items, k, int(time.time()))


def report(db, config):
    halted = db.execute("select halt from control where id=1").fetchone()[0]
    print(
        "PAPER ONLY | live orders disabled |",
        "HALTED" if halted else "paper fills enabled",
    )
    fresh = True
    now = int(time.time())
    if problems := list(paper_config.errors(config)):
        print("Invalid risk configuration —", *problems)
        return False
    s = wallet.state(db, config, now)
    print(
        "Paper USD",
        {
            key: s[key] / 100 if s[key] is not None else "unmarked"
            for key in ("initial", "cash", "equity", "budget", "exposure", "fees")
        },
        flush=True,
    )
    for asset in config["assets"]:
        row = db.execute(
            "select t,payload from journal where a=? order by rowid desc limit 1",
            (asset,),
        ).fetchone()
        if not row:
            print(asset, "no cycle recorded")
            fresh = False
            continue
        age = now - row["t"]
        entry = json.loads(row["payload"])
        fresh &= 0 <= age <= 30
        print(
            asset,
            f"{age}s ago",
            entry.get("ticker", "no market"),
            entry["decision"],
            entry["risk"],
            (
                f"{entry['model']} UP {entry['prob']:.2%}"
                if "prob" in entry
                else (
                    entry.get("error", "")
                    if entry["risk"] != entry.get("error")
                    else ""
                )
            ),
            "warnings",
            entry.get("warnings", []),
            flush=True,
        )
    return fresh


def main(argv=None):
    import argparse
    import os

    parser = argparse.ArgumentParser(
        description="Local paper team. No live order support."
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--once", action="store_true", help="Run one paper cycle and exit"
    )
    modes.add_argument(
        "--status", action="store_true", help="Show journal freshness and stop state"
    )
    modes.add_argument(
        "--halt", action="store_true", help="Persistently block new simulated fills"
    )
    modes.add_argument(
        "--diagnose-eth",
        action="store_true",
        help="Check V4 parity and one live observation without trading",
    )
    args = parser.parse_args(argv)
    if not Path("team.json").is_file():
        parser.error("Run from the project root containing team.json")
    if (
        not (args.halt or args.status)
        and os.getenv("KALSHI_LIVE_TRADING_ENABLED", "false").strip().lower() != "false"
    ):
        parser.error(
            "Set KALSHI_LIVE_TRADING_ENABLED=false. Only paper mode is supported."
        )
    if args.diagnose_eth:
        return diagnose(read("team.json"))
    started = int(time.time())
    producer = None
    monitor = None
    db = connect()
    try:
        if args.halt:
            with db:
                db.execute("update control set halt=1 where id=1")
            print("HALTED | new team paper fills blocked")
            return 0
        due = 0
        while True:
            try:
                config = json.loads(Path("team.json").read_text(encoding="utf-8-sig"))
            except (OSError, ValueError):
                parser.error("Cannot read team.json as UTF-8 JSON")
            config = wallet.config(db, config)
            if args.status:
                return 0 if report(db, config) else 1
            if not due:
                if not args.once:
                    monitor = wallet.Monitor(connect, lambda: read("team.json"))
                    monitor.started = started
                    monitor.thread.start()
                print(
                    "PAPER ONLY | live orders disabled | starting public data checks",
                    flush=True,
                )
            if (
                producer is not None
                and not args.once
                and not producer.thread.is_alive()
                and time.time() >= retry_at
            ):
                producer.close()
                producer = None
            if producer is None and config["assets"].get("ETH", {}).get("enabled"):
                retry_at = time.time() + 300
                producer = EthProducer()
                if args.once:
                    producer.run(once=True)
                else:
                    producer.thread.start()
            if not config["news_enabled"]:
                errors = ["News disabled"]
                due = 1
            elif time.time() >= due:
                errors = news(db)
                due = time.time() + config["news_seconds"]
            cycle(db, config, errors, producer, monitor)
            report(db, config)
            if args.once:
                return 0
            time.sleep(10)
    except KeyboardInterrupt:
        print("Paper team stopped.")
        return 0
    finally:
        db.close()
        if monitor is not None:
            monitor.close()
        if producer is not None:
            producer.close()


if __name__ == "__main__":
    raise SystemExit(main())
