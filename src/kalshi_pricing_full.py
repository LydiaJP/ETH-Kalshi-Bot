import json
import time
from pathlib import Path

import pandas as pd
import requests

from src.kalshi_pricing import KalshiPricing


class FullKalshiPricing(KalshiPricing):

    BATCH_SIZE = 10
    EXPECTED_CANDLES = 15

    def __init__(self):

        super().__init__()

        # Preserve the existing pricing cache.
        self.directory = Path(
            "data/kalshi/pricing/full"
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.failures = []

        self.stats = {
            "cached": 0,
            "archived": 0,
            "batched": 0,
            "fallback": 0,
            "failed": 0,
            "batch_requests": 0
        }

    def load_contracts(self):

        df = pd.read_csv(
            "data/kalshi/combined/"
            "combined_markets.csv"
        )

        for column in [
            "open_time",
            "close_time",
            "settlement_ts"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True,
                errors="coerce"
            )

        df = df.rename(columns={
            "open_time": "contract_start",
            "close_time": "contract_end"
        })

        df = df.dropna(subset=[
            "ticker",
            "contract_start",
            "contract_end",
            "settlement_ts"
        ])

        df = df[
            df["result"].isin(["yes", "no"])
        ].copy()

        duration = (
            df["contract_end"]
            - df["contract_start"]
        ).dt.total_seconds() / 60

        df = df[duration == 15]

        df = df.drop_duplicates("ticker")

        return df.sort_values(
            "contract_start"
        ).reset_index(drop=True)

    def read_cache(self, contract):

        ticker = contract["ticker"]

        path = self.get_cache_path(ticker)

        if not path.exists():

            return None

        try:

            with open(
                path,
                encoding="utf-8"
            ) as file:

                response = json.load(file)

            if response.get("ticker") != ticker:

                return None

            records = self.normalize_candlesticks(
                contract,
                response
            )

            timestamps = {
                row["timestamp"]
                for row in records
            }

            if len(timestamps) != self.EXPECTED_CANDLES:

                return None

            return records

        except (
            OSError,
            ValueError,
            TypeError,
            KeyError
        ):

            return None

    def save_cache(self, ticker, response):

        path = self.get_cache_path(ticker)

        temporary_path = path.with_suffix(
            ".tmp"
        )

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(response, file)

        temporary_path.replace(path)

    def fetch_single(self, contract):

        # Remove incomplete cache entries so the
        # inherited collector can request fresh data.
        path = self.get_cache_path(
            contract["ticker"]
        )

        if path.exists():

            if self.read_cache(contract) is None:

                path.unlink()

        response, _ = self.get_candlesticks(
            contract
        )

        return self.normalize_candlesticks(
            contract,
            response
        )

    def fetch_batch(self, contracts):

        tickers = [
            row["ticker"]
            for row in contracts
        ]

        start = min(
            row["contract_start"]
            for row in contracts
        )

        end = max(
            row["contract_end"]
            for row in contracts
        )

        params = {
            "market_tickers": ",".join(tickers),
            "start_ts": int(start.timestamp()),
            "end_ts": int(end.timestamp()),
            "period_interval": 1
        }

        self.stats["batch_requests"] += 1

        try:

            response = self.client.get(
                "/markets/candlesticks",
                params=params
            )

        finally:

            time.sleep(self.request_delay)

        markets = {}

        for market in response.get(
            "markets", []
        ):

            ticker = (
                market.get("market_ticker")
                or market.get("ticker")
            )

            if ticker:

                markets[ticker] = market

        return markets

    def record_failure(self, contract, error):

        self.stats["failed"] += 1

        self.failures.append({
            "ticker": contract["ticker"],
            "error": str(error)
        })

        print(
            f"Failed: {contract['ticker']} "
            f"| {error}"
        )

    @staticmethod
    def is_rate_limit(error):

        return (
            isinstance(error, requests.HTTPError)
            and error.response is not None
            and error.response.status_code == 429
        )

    def validate_contract_records(
        self,
        contract,
        records
    ):

        if not records:

            raise RuntimeError(
                "No usable candles."
            )

        timestamps = [
            row["timestamp"]
            for row in records
        ]

        if len(timestamps) != len(set(timestamps)):

            raise RuntimeError(
                "Duplicate candle timestamps."
            )

        expected = set(pd.date_range(
            start=contract["contract_start"]
            + pd.Timedelta(minutes=1),
            end=contract["contract_end"],
            freq="1min"
        ))

        actual = set(timestamps)

        if actual != expected:

            raise RuntimeError(
                f"Incomplete candle history: "
                f"{len(actual)}/15"
            )

        return records

    def print_progress(
        self,
        completed,
        total,
        started
    ):

        elapsed = time.time() - started

        remaining = total - completed

        speed = completed / max(
            elapsed, 0.001
        )

        eta = remaining / max(
            speed, 0.001
        )

        print(
            f"{completed:,}/{total:,} | "
            f"Cached: {self.stats['cached']:,} | "
            f"Archived: {self.stats['archived']:,} | "
            f"Batched: {self.stats['batched']:,} | "
            f"Fallback: {self.stats['fallback']:,} | "
            f"Failed: {self.stats['failed']:,} | "
            f"Elapsed: {elapsed / 60:.1f} min | "
            f"ETA: {eta / 60:.1f} min"
        )

    def download_all(self, contracts):

        records = []

        archived = []
        recent = []

        started = time.time()

        total = len(contracts)

        completed = 0

        print("\nCHECKING EXISTING CACHE")
        print("=" * 65)

        for contract in contracts.to_dict(
            orient="records"
        ):

            cached = self.read_cache(
                contract
            )

            if cached is not None:

                records.extend(cached)

                self.stats["cached"] += 1

                completed += 1

            elif (
                contract["settlement_ts"]
                < self.cutoff
            ):

                archived.append(contract)

            else:

                recent.append(contract)

        print(
            f"Cached contracts: "
            f"{len(records) // 15:,}"
        )

        print(
            f"Archived requests needed: "
            f"{len(archived):,}"
        )

        print(
            f"Recent contracts needed: "
            f"{len(recent):,}"
        )

        print("\nDOWNLOADING RECENT CONTRACTS")
        print("=" * 65)

        # Process recent contracts in small batches.
        for start in range(
            0,
            len(recent),
            self.BATCH_SIZE
        ):

            batch = recent[
                start:start + self.BATCH_SIZE
            ]

            try:

                markets = self.fetch_batch(batch)

            except Exception as error:

                if self.is_rate_limit(error):

                    raise

                print(
                    f"Batch request failed: {error}"
                )

                markets = {}

            for contract in batch:

                ticker = contract["ticker"]

                try:

                    market = markets.get(ticker)

                    normalized = None

                    if market:

                        response = {
                            "ticker": ticker,
                            "candlesticks": market.get(
                                "candlesticks", []
                            )
                        }

                        try:

                            normalized = (
                                self.normalize_candlesticks(
                                    contract,
                                    response
                                )
                            )

                            normalized = (
                                self.validate_contract_records(
                                    contract,
                                    normalized
                                )
                            )

                        except RuntimeError:

                            normalized = None

                        if normalized is not None:

                            self.save_cache(
                                ticker,
                                response
                            )

                            self.stats["batched"] += 1

                    if normalized is None:

                        normalized = self.fetch_single(
                            contract
                        )

                        normalized = (
                            self.validate_contract_records(
                                contract,
                                normalized
                            )
                        )

                        self.stats["fallback"] += 1

                    records.extend(normalized)

                except Exception as error:

                    if self.is_rate_limit(error):

                        raise

                    self.record_failure(
                        contract,
                        error
                    )

                completed += 1

            self.print_progress(
                completed,
                total,
                started
            )

        print("\nDOWNLOADING ARCHIVED CONTRACTS")
        print("=" * 65)

        for contract in archived:

            try:

                normalized = self.fetch_single(
                    contract
                )

                normalized = (
                    self.validate_contract_records(
                        contract,
                        normalized
                    )
                )

                records.extend(normalized)

                self.stats["archived"] += 1

            except Exception as error:

                if self.is_rate_limit(error):

                    raise

                self.record_failure(
                    contract,
                    error
                )

            completed += 1

            if (
                completed % 100 == 0
                or completed == total
            ):

                self.print_progress(
                    completed,
                    total,
                    started
                )

        return pd.DataFrame(records)

    def report_full(
        self,
        contracts,
        prices
    ):

        collected = prices["ticker"].nunique()

        requested = len(contracts)

        print("\nFULL HISTORICAL PRICING REPORT")
        print("=" * 65)

        print(
            f"Requested contracts: {requested:,}"
        )

        print(
            f"Collected contracts: {collected:,}"
        )

        print(
            f"Missing contracts: "
            f"{requested - collected:,}"
        )

        print(
            f"Contract coverage: "
            f"{collected / requested:.2%}"
        )

        print(
            f"Collected candles: {len(prices):,}"
        )

        print(
            f"Expected candles: "
            f"{requested * 15:,}"
        )

        print(
            f"Valid quotes: "
            f"{prices['valid_quote'].sum():,}"
        )

        print(
            f"Invalid quotes: "
            f"{(~prices['valid_quote']).sum():,}"
        )

        print(
            f"Average spread: "
            f"{prices.loc[prices['valid_quote'], 'spread'].mean() * 100:.3f} cents"
        )

        print(
            f"First candle: "
            f"{prices['timestamp'].min()}"
        )

        print(
            f"Last candle: "
            f"{prices['timestamp'].max()}"
        )

        print("\nCOLLECTION METHODS")
        print("=" * 65)

        for key, value in self.stats.items():

            print(f"{key}: {value:,}")

        print("\nCANDLES PER CONTRACT")
        print("=" * 65)

        print(
            prices.groupby("ticker")
            .size()
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nMARKET DATA SUMMARY")
        print("=" * 65)

        print(
            prices[[
                "yes_bid_close",
                "yes_ask_close",
                "market_midpoint",
                "spread",
                "volume",
                "open_interest"
            ]].describe().to_string()
        )

    def run(self):

        contracts = self.load_contracts()

        print(
            f"Historical cutoff: {self.cutoff}"
        )

        print(
            f"Total eligible contracts: "
            f"{len(contracts):,}"
        )

        print(
            f"Batch size: {self.BATCH_SIZE}"
        )

        try:

            prices = self.download_all(
                contracts
            )

        except KeyboardInterrupt:

            print(
                "\nCollection interrupted. "
                "Completed downloads are cached."
            )

            return

        except requests.HTTPError as error:

            if self.is_rate_limit(error):

                print(
                    "\nAPI rate limit reached. "
                    "Resume later using the same command."
                )

                return

            raise

        finally:

            pd.DataFrame(
                self.failures,
                columns=["ticker", "error"]
            ).to_csv(
                self.directory /
                "failed_contracts.csv",
                index=False
            )

        if prices.empty:

            raise RuntimeError(
                "No pricing data collected."
            )

        prices = self.validate_prices(prices)

        prices.to_csv(
            self.directory /
            "all_contract_prices.csv",
            index=False
        )

        prices.to_pickle(
            self.directory /
            "all_contract_prices.pkl"
        )

        missing = contracts[
            ~contracts["ticker"].isin(
                prices["ticker"]
            )
        ]

        missing.to_csv(
            self.directory /
            "missing_contracts.csv",
            index=False
        )

        self.report_full(
            contracts,
            prices
        )

        print("\nFILES SAVED")
        print("=" * 65)

        for path in sorted(
            self.directory.iterdir()
        ):

            print(path)

        print(
            "\nExpanded pricing collection complete."
        )


if __name__ == "__main__":

    print("=" * 65)
    print("ETH KALSHI BOT - FULL HISTORICAL PRICING")
    print("=" * 65)

    collector = FullKalshiPricing()

    collector.run()
