"""Point-in-time headline features, economic events and realized ETH reactions."""
import hashlib
import math
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from statistics import mean
from xml.etree import ElementTree
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from src.demo_accounting import timestamp
from src.market_data import MarketData
from src.reliable_io import atomic_json, read_json

FEEDS = {
    "Federal Reserve": ("https://www.federalreserve.gov/feeds/press_all.xml", 1.0),
    "Bureau of Labor Statistics": ("https://www.bls.gov/feed/bls_latest.rss", 1.0),
    "SEC": ("https://www.sec.gov/news/pressreleases.rss", 1.0),
    "Ethereum Foundation": ("https://blog.ethereum.org/en/feed.xml", 1.0),
    "Decrypt": ("https://decrypt.co/feed", 0.75),
    "Cointelegraph": ("https://cointelegraph.com/rss", 0.75),
    "BBC World": ("https://feeds.bbci.co.uk/news/world/rss.xml", 0.85),
    "Ethereum Magicians": ("https://ethereum-magicians.org/latest.rss", 0.40),
}
BLS_CALENDAR = "https://www.bls.gov/schedule/news_release/bls.ics"
FED_CALENDAR = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
ET = ZoneInfo("America/New_York")
HORIZONS = (1, 3, 5, 15, 30)
GROUPS = {
    "security": r"\b(hack(?:ed)?|exploit(?:ed)?|breach|stolen|drainer|attack)\b",
    "etf": r"\b(etf|etfs|exchange.traded fund)\b",
    "rates": r"\b(fomc|interest rates?|monetary policy|rate (?:cut|hike|decision)|federal reserve)\b",
    "inflation/employment": r"\b(inflation|cpi|ppi|consumer price index|producer price index|payrolls?|employment situation|jobless claims)\b",
    "regulation": r"\b(regulat\w+|sec|lawsuit|ban|enforcement|legislation)\b",
    "network": r"\b(mainnet|upgrade|hard fork|fork|rollup|validator|pectra|fusaka|glamsterdam)\b",
    "institutions": r"\b(institutional|blackrock|fidelity|treasury|custody|adoption|bank)\b",
    "geopolitics": r"\b(tariffs?|sanctions?|war|ceasefire|trade deal|recession)\b",
}
POSITIVE = r"\b(approval|approved|inflows?|surge|rally|rise|gains?|recover\w*|upgrade|adoption|rate cut)\b"
NEGATIVE = r"\b(reject\w*|outflows?|crash|selloff|slump|hack\w*|exploit\w*|breach|stolen|ban|rate hike|sanctions?)\b"
CRYPTO = r"\b(ethereum|ether|eth|bitcoin|btc|crypto\w*|digital assets?)\b"


def classify(title, credibility):
    text = title.lower()
    crypto = re.search(CRYPTO, text)
    direct = re.search(r"\b(ethereum|ether|eth)\b", text)
    event = next((key for key, expression in GROUPS.items() if re.search(expression, text)), "market")
    if direct:
        relevance = 1.0
    elif crypto:
        relevance = 0.65
    elif event in ("rates", "inflation/employment", "geopolitics"):
        relevance = 0.50
    else:
        relevance = 0.0
    positive = len(re.findall(POSITIVE, text))
    negative = len(re.findall(NEGATIVE, text))
    sentiment = (positive > negative) - (negative > positive)
    impact = credibility * relevance
    if event in ("rates", "inflation/employment", "geopolitics"):
        impact = credibility * max(relevance, 0.80)
    elif event == "security" and crypto:
        impact = min(1.0, impact * 1.35)
    elif event not in ("security", "etf", "regulation"):
        impact *= 0.70
    return event, relevance, sentiment, impact


def feed_articles(body, source, credibility, ingested):
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
        raise ValueError("UNSUPPORTED_FEED_XML")
    root = ElementTree.fromstring(body)
    for item in root.iter():
        if item.tag.split("}")[-1] not in ("item", "entry"):
            continue
        fields = {child.tag.split("}")[-1]: child for child in item}
        if "title" not in fields:
            continue
        title = " ".join("".join(fields["title"].itertext()).split())[:280]
        raw = next((fields[tag].text for tag in ("pubDate", "published", "date") if tag in fields), None)
        if not title or not raw:
            continue
        try:
            try:
                published = timestamp(raw)
            except ValueError:
                parsed = parsedate_to_datetime(raw)
                if parsed.tzinfo is None:
                    continue
                published = parsed.astimezone(timezone.utc)
        except (TypeError, ValueError, OverflowError):
            continue
        if not timedelta(0) <= ingested - published <= timedelta(days=1):
            continue
        event, relevance, sentiment, impact = classify(title, credibility)
        if not relevance:
            continue
        tokens = " ".join(re.findall(r"[a-z0-9]+", title.lower()))
        identifier = hashlib.sha256(tokens.encode()).hexdigest()
        yield identifier, title, source, credibility, published.isoformat(), ingested.isoformat(), event, relevance, sentiment, impact


def bls_events(body):
    text = re.sub(r"\r?\n[ \t]", "", body.decode("utf-8"))
    for event in text.split("BEGIN:VEVENT")[1:]:
        title = re.search(r"^SUMMARY:(.+)", event, re.M)
        starts = re.search(r"^DTSTART(?:;TZID=(?:US-Eastern|America/New_York))?:(\d{8}T\d{6})(Z?)", event, re.M)
        if title and starts and re.search(r"employment situation|consumer price index|producer price index",
                                          title[1], re.I):
            when = datetime.strptime(starts[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc if starts[2] else ET)
            yield {"title": title[1].strip()[:180], "at": when.astimezone(timezone.utc).isoformat(),
                   "source": "Bureau of Labor Statistics", "time_estimated": False}


def fomc_events(body):
    text = body.decode("utf-8")
    parts = re.split(r"(\d{4}) FOMC Meetings", text)
    for year, section in zip(parts[1::2], parts[2::2]):
        schedule = re.findall(
            r'fomc-meeting__month[^>]*>\s*(?:<strong>)?([A-Za-z]+)(?:</strong>)?\s*</div>\s*'
            r'<div[^>]+fomc-meeting__date[^>]*>\s*(\d{1,2})\s*[-–]\s*(\d{1,2})\*?\s*</div>',
            section,
        )
        for month, _, day in schedule:
            try:
                when = datetime.strptime(f"{year} {month} {day} 14:00", "%Y %B %d %H:%M").replace(tzinfo=ET)
            except ValueError:
                continue
            yield {"title": "FOMC decision window", "at": when.astimezone(timezone.utc).isoformat(),
                   "source": "Federal Reserve", "time_estimated": True}


def fetch_document(url, etag=None):
    headers = {"User-Agent": "ETH Kalshi Bot research feed reader", "Accept": "*/*"}
    if etag:
        headers["If-None-Match"] = etag
    with requests.get(url, timeout=(4, 6), allow_redirects=False, headers=headers, stream=True) as response:
        if response.status_code == 304:
            return None, etag
        if response.status_code != 200:
            raise ValueError(f"HTTP {response.status_code}")
        chunks = []
        size = 0
        for part in response.iter_content(chunk_size=16384):
            size += len(part)
            if size > 1_048_576:
                raise ValueError("FEED_SIZE_LIMIT")
            chunks.append(part)
        return b"".join(chunks), response.headers.get("ETag")


class NewsIntelligence:
    def __init__(self, root, candles=Path("data/live/candles/ETH_1m.csv")):
        self.path = root / "news.db"
        self.status_path = root / "news_status.json"
        self.candles = candles
        self.etags = {}
        root.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS articles (
                    id TEXT PRIMARY KEY, headline TEXT NOT NULL, source TEXT NOT NULL, credibility REAL,
                    published TEXT NOT NULL, ingested TEXT NOT NULL, category TEXT,
                    relevance REAL, sentiment INTEGER, impact REAL
                );
                CREATE INDEX IF NOT EXISTS articles_at ON articles (ingested);
                CREATE TABLE IF NOT EXISTS reactions (
                    id TEXT NOT NULL, minutes INTEGER NOT NULL, move REAL NOT NULL,
                    PRIMARY KEY (id, minutes)
                );
            """)

    def store(self, rows):
        with closing(sqlite3.connect(self.path)) as db, db:
            for row in rows:
                recent = db.execute("SELECT headline FROM articles WHERE ingested >= ?",
                                    ((timestamp(row[5]) - timedelta(hours=4)).isoformat(),))
                words = set(re.findall(r"[a-z0-9]+", row[1].lower()))
                if any(self.similar(words, title) for (title,) in recent):
                    continue
                db.execute("INSERT OR IGNORE INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", row)

    @staticmethod
    def similar(words, other):
        last = set(re.findall(r"[a-z0-9]+", other.lower()))
        return bool(words | last) and len(words & last) / len(words | last) >= 0.85

    def as_of(self, at):
        return self.features_as_of(self.path, at)

    @classmethod
    def read_sentiment(cls, path, at):
        return cls.features_as_of(path, at)["sentiment"]

    @staticmethod
    def features_as_of(path, at):
        with closing(sqlite3.connect(path, timeout=0.20)) as db:
            db.row_factory = sqlite3.Row
            rows = db.execute("""
                SELECT * FROM articles WHERE ingested <= ? AND published <= ? AND published >= ?
                ORDER BY impact DESC, published DESC LIMIT 50
            """, (at.isoformat(), at.isoformat(), (at - timedelta(hours=2)).isoformat())).fetchall()
        signal = 0.0
        trigger = None
        groups = {}
        for item in rows:
            age = (at - timestamp(item["published"])).total_seconds()
            weight = item["relevance"] * item["credibility"] * 0.5 ** (age / 900)
            signal += item["sentiment"] * weight
            groups[item["category"]] = groups.get(item["category"], 0) + 1
            hazard = item["category"] in ("security", "rates", "inflation/employment", "geopolitics", "regulation")
            if (
                trigger is None and hazard and item["impact"] >= 0.78 and item["credibility"] >= 0.8
                and age <= 900 and at - timestamp(item["ingested"]) <= timedelta(minutes=5)
            ):
                trigger = item["headline"]
        return {
            "sentiment": math.tanh(signal), "headlines": [dict(row) for row in rows[:12]],
            "categories": groups, "unexpected_impact": trigger,
        }

    def correlation(self, now):
        if not self.candles.exists():
            return [], None
        data = pd.read_csv(self.candles, usecols=["timestamp", "close"]).tail(1440)
        closes = data.set_index(pd.to_datetime(data["timestamp"], utc=True))["close"]
        closes.index += pd.Timedelta(minutes=1)
        with closing(sqlite3.connect(self.path)) as db, db:
            observations = db.execute("SELECT id, ingested FROM articles WHERE ingested >= ?",
                                      ((now - timedelta(days=1)).isoformat(),)).fetchall()
            for identifier, ingested in observations:
                baseline = pd.Timestamp(ingested).floor("min")
                if baseline not in closes or not 0 < closes[baseline]:
                    continue
                for minutes in HORIZONS:
                    ahead = baseline + pd.Timedelta(minutes=minutes)
                    if ahead in closes and ahead <= now:
                        move = float(closes[ahead] / closes[baseline] - 1)
                        if math.isfinite(move):
                            db.execute("INSERT OR IGNORE INTO reactions VALUES (?, ?, ?)", (identifier, minutes, move))
            rows = db.execute(
                """SELECT a.sentiment, a.category, r.minutes, r.move, a.ingested
                   FROM reactions r JOIN articles a ON a.id=r.id ORDER BY a.ingested DESC LIMIT 5000"""
            ).fetchall()
        stats = []
        for minutes in HORIZONS:
            # Overlapping headline bursts are one observation per horizon-sized interval.
            group = {}
            for sentiment, _, horizon, move, ingested in rows:
                if horizon == minutes:
                    key = int(timestamp(ingested).timestamp()) // (minutes * 60)
                    group.setdefault(key, (sentiment, move))
            x, y = zip(*group.values()) if group else ((), ())
            correlation = float(np.corrcoef(x, y)[0, 1]) if len(x) >= 30 and np.std(x) and np.std(y) else None
            stats.append({"minutes": minutes, "observations": len(x),
                          "mean_eth_move": mean(y) if y else None, "sentiment_correlation": correlation})
        return stats, closes

    @staticmethod
    def bitcoin_correlation(closes):
        if closes is None:
            return None
        btc = MarketData("BTC-USD").get_candles(1, limit=120)["close"]
        btc.index += pd.Timedelta(minutes=1)
        pairs = pd.concat([closes.pct_change(), btc.pct_change()], axis=1, join="inner").dropna()
        if len(pairs) >= 30 and (pairs.std() > 0).all():
            return {"samples": len(pairs), "return_correlation": float(pairs.iloc[:, 0].corr(pairs.iloc[:, 1]))}
        return None

    def refresh(self, now):
        try:
            previous = read_json(self.status_path)
        except FileNotFoundError:
            previous = {}
        sources = {}
        calendars = previous.get("calendar_sources", {})
        calendar_due = not calendars or now - timestamp(previous["calendar_checked"]) >= timedelta(hours=1)

        def feed(name, url, credibility):
            try:
                content, etag = fetch_document(url, self.etags.get(url))
                instant = datetime.now(timezone.utc)
                records = list(feed_articles(content, name, credibility, instant)) if content else []
                return name, url, etag, records, "connected"
            except (OSError, ValueError, ElementTree.ParseError, requests.RequestException) as error:
                return name, url, self.etags.get(url), [], type(error).__name__

        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = [pool.submit(feed, name, url, credibility) for name, (url, credibility) in FEEDS.items()]
            for future in pending:
                name, url, etag, records, health = future.result()
                self.store(records)
                self.etags[url] = etag
                sources[name] = health

        now = datetime.now(timezone.utc)
        if calendar_due:
            for label, url, parse in (("BLS", BLS_CALENDAR, bls_events), ("FOMC", FED_CALENDAR, fomc_events)):
                try:
                    content, _ = fetch_document(url)
                    calendars[label] = {"checked": now.isoformat(), "events": [
                        row for row in parse(content) if -timedelta(minutes=10) <= timestamp(row["at"]) - now <= timedelta(days=45)
                    ]}
                except (OSError, ValueError, requests.RequestException):
                    continue
        try:
            reactions, closes = self.correlation(now)
        except (OSError, ValueError, KeyError):
            reactions, closes = previous.get("reactions", []), None
        btc = previous.get("bitcoin_correlation")
        if not btc or now - timestamp(btc["as_of"]) >= timedelta(minutes=15):
            try:
                result = self.bitcoin_correlation(closes)
                if result is not None:
                    btc = {"as_of": now.isoformat(), **result}
            except (OSError, ValueError, RuntimeError, requests.RequestException):
                pass

        events = sorted(
            (event for source in calendars.values()
             if now - timestamp(source["checked"]) <= timedelta(days=1)
             for event in source["events"] if timestamp(event["at"]) >= now - timedelta(minutes=5)),
            key=lambda item: item["at"],
        )[:15]
        state = {
            **self.as_of(now), "updated_at": now.isoformat(), "sources": sources,
            "events": events, "calendar_sources": calendars, "reactions": reactions,
            "calendar_checked": now.isoformat() if calendar_due else previous["calendar_checked"],
            "bitcoin_correlation": btc,
        }
        atomic_json(self.status_path, state)
        return state
