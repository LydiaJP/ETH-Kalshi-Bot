import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from src.kalshi_client import KalshiClient


class KalshiPricing:

    def __init__(self):

        self.client = KalshiClient()

        self.directory = Path(
            "data/kalshi/pricing"
        )

        self.cache_directory = (
            self.directory / "cache"
        )

        self.cache_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.request_delay = 0.30

        self.cutoff = pd.to_datetime(
            self.client.get(
                "/historical/cutoff"
            )["market_settled_ts"],
            utc=True
        )

    def load_predictions(self):

        df = pd.read_csv(
            "data/holdout_predictions_v3.csv"
        )

        for column in [
            "timestamp",
            "contract_start",
            "contract_end",
            "settlement_ts"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True
            )

        if df.duplicated(
            ["ticker", "timestamp"]
        ).any():

            raise RuntimeError(
                "Duplicate prediction records."
            )

        return df.sort_values("timestamp")

    def get_contracts(self, predictions):

        return predictions[[
            "ticker",
            "contract_start",
            "contract_end",
            "settlement_ts"
        ]].drop_duplicates(
            "ticker"
        ).sort_values(
            "contract_start"
        )

    def get_cache_path(self, ticker):

        return (
            self.cache_directory /
            f"{ticker}.json"
        )

    def get_candlesticks(self, contract):

        ticker = contract["ticker"]

        cache_path = self.get_cache_path(
            ticker
        )

        if cache_path.exists():

            try:

                with open(
                    cache_path,
                    "r",
                    encoding="utf-8"
                ) as file:

                    cached = json.load(file)

                if (
                    cached.get("ticker") == ticker
                    and cached.get("candlesticks")
                ):

                    return cached, True

            except (
                OSError,
                json.JSONDecodeError
            ):

                pass

        params = {
            "start_ts": int(
                contract[
                    "contract_start"
                ].timestamp()
            ),
            "end_ts": int(
                contract[
                    "contract_end"
                ].timestamp()
            ),
            "period_interval": 1
        }

        recent_endpoint = (
            f"/series/KXETH15M/markets/"
            f"{ticker}/candlesticks"
        )

        historical_endpoint = (
            f"/historical/markets/"
            f"{ticker}/candlesticks"
        )

        if (
            contract["settlement_ts"]
            < self.cutoff
        ):

            endpoints = [
                historical_endpoint,
                recent_endpoint
            ]

        else:

            endpoints = [
                recent_endpoint,
                historical_endpoint
            ]

        for endpoint in endpoints:

            try:

                response = self.client.get(
                    endpoint,
                    params=params
                )

            except requests.HTTPError as error:

                status = (
                    error.response.status_code
                    if error.response is not None
                    else None
                )

                if status == 404:

                    time.sleep(
                        self.request_delay
                    )

                    continue

                raise

            finally:

                time.sleep(
                    self.request_delay
                )

            if not response.get(
                "candlesticks"
            ):

                continue

            if response.get("ticker") != ticker:

                raise RuntimeError(
                    "Unexpected response ticker."
                )

            temporary_path = (
                cache_path.with_suffix(".tmp")
            )

            with open(
                temporary_path,
                "w",
                encoding="utf-8"
            ) as file:

                json.dump(response, file)

            temporary_path.replace(
                cache_path
            )

            return response, False

        raise RuntimeError(
            f"No candles returned for {ticker}"
        )

    @staticmethod
    def parse_number(value):

        if value is None or value == "":

            return np.nan

        try:

            return float(value)

        except (TypeError, ValueError):

            return np.nan

    def parse_price(self, candle, group, field):

        values = candle.get(group) or {}

        value = values.get(
            f"{field}_dollars"
        )

        if value is None:

            value = values.get(field)

        return self.parse_number(value)

    def normalize_candlesticks(
        self,
        contract,
        response
    ):

        records = []

        ticker = contract["ticker"]

        for candle in response.get(
            "candlesticks", []
        ):

            timestamp = pd.to_datetime(
                candle.get("end_period_ts"),
                unit="s",
                utc=True,
                errors="coerce"
            )

            if pd.isna(timestamp):

                continue

            if not (
                contract["contract_start"]
                < timestamp
                <= contract["contract_end"]
            ):

                continue

            record = {
                "ticker": ticker,
                "timestamp": timestamp,
                "contract_start": contract[
                    "contract_start"
                ],
                "contract_end": contract[
                    "contract_end"
                ]
            }

            for group in [
                "price",
                "yes_bid",
                "yes_ask"
            ]:

                for field in [
                    "open",
                    "high",
                    "low",
                    "close"
                ]:

                    record[
                        f"{group}_{field}"
                    ] = self.parse_price(
                        candle,
                        group,
                        field
                    )

            record["price_mean"] = (
                self.parse_price(
                    candle,
                    "price",
                    "mean"
                )
            )

            record["volume"] = (
                self.parse_number(
                    candle.get(
                        "volume_fp",
                        candle.get("volume")
                    )
                )
            )

            record["open_interest"] = (
                self.parse_number(
                    candle.get(
                        "open_interest_fp",
                        candle.get(
                            "open_interest"
                        )
                    )
                )
            )

            records.append(record)

        return records

    def download(self, contracts):

        records = []
        failures = []

        cached_count = 0
        downloaded_count = 0

        started = time.time()

        total = len(contracts)

        print("\nDOWNLOADING CONTRACT PRICES")
        print("-" * 60)

        for number, (_, contract) in enumerate(
            contracts.iterrows(),
            start=1
        ):

            ticker = contract["ticker"]

            try:

                response, cached = (
                    self.get_candlesticks(
                        contract
                    )
                )

                normalized = (
                    self.normalize_candlesticks(
                        contract,
                        response
                    )
                )

                if not normalized:

                    raise RuntimeError(
                        "No usable candles."
                    )

                records.extend(normalized)

                if cached:

                    cached_count += 1

                else:

                    downloaded_count += 1

            except Exception as error:

                failures.append({
                    "ticker": ticker,
                    "error": str(error)
                })

                print(
                    f"Failed: {ticker} | {error}"
                )

                # Stop on persistent rate limiting.
                if isinstance(
                    error,
                    requests.HTTPError
                ):

                    if (
                        error.response is not None
                        and error.response.status_code
                        == 429
                    ):

                        print(
                            "Rate limit reached. "
                            "Resume later."
                        )

                        break

            if (
                number % 25 == 0
                or number == total
            ):

                elapsed = (
                    time.time() - started
                )

                print(
                    f"{number:,}/{total:,} | "
                    f"Candles: {len(records):,} | "
                    f"Cached: {cached_count:,} | "
                    f"Downloaded: {downloaded_count:,} | "
                    f"Failed: {len(failures):,} | "
                    f"Elapsed: {elapsed / 60:.1f} min"
                )

        pd.DataFrame(
            failures,
            columns=["ticker", "error"]
        ).to_csv(
            self.directory /
            "failed_contracts.csv",
            index=False
        )

        if not records:

            raise RuntimeError(
                "No pricing records collected."
            )

        return pd.DataFrame(records)

    def validate_prices(self, df):

        df = df.drop_duplicates()

        if df.duplicated(
            ["ticker", "timestamp"]
        ).any():

            raise RuntimeError(
                "Conflicting pricing candles."
            )

        df = df.sort_values(
            ["ticker", "timestamp"]
        ).copy()

        bid = df["yes_bid_close"]
        ask = df["yes_ask_close"]

        df["valid_quote"] = (
            bid.notna()
            & ask.notna()
            & bid.between(0, 1)
            & ask.between(0, 1)
            & (bid <= ask)
        )

        # Buying NO is equivalent to
        # crossing the opposite YES bid.
        df["no_ask_close"] = (
            1 - df["yes_bid_close"]
        )

        df["no_bid_close"] = (
            1 - df["yes_ask_close"]
        )

        df["spread"] = ask - bid

        df["market_midpoint"] = (
            bid + ask
        ) / 2

        df["valid_yes_entry"] = (
            df["valid_quote"]
            & (ask > 0)
            & (ask < 1)
        )

        df["valid_no_entry"] = (
            df["valid_quote"]
            & (df["no_ask_close"] > 0)
            & (df["no_ask_close"] < 1)
        )

        df["minutes_remaining"] = (
            (
                df["contract_end"]
                - df["timestamp"]
            ).dt.total_seconds() / 60
        )

        return df

    def match_predictions(
        self,
        predictions,
        prices
    ):

        columns = [
            "ticker",
            "timestamp",
            "price_close",
            "yes_bid_close",
            "yes_ask_close",
            "no_bid_close",
            "no_ask_close",
            "spread",
            "market_midpoint",
            "volume",
            "open_interest",
            "valid_quote",
            "valid_yes_entry",
            "valid_no_entry"
        ]

        matched = predictions.merge(
            prices[columns],
            on=["ticker", "timestamp"],
            how="left",
            validate="one_to_one",
            indicator=True
        )

        matched["price_matched"] = (
            matched["_merge"] == "both"
        )

        matched = matched.drop(
            columns="_merge"
        )

        return matched.sort_values(
            "timestamp"
        )

    def report(
        self,
        predictions,
        contracts,
        prices,
        matched
    ):

        print("\nHISTORICAL PRICING REPORT")
        print("=" * 60)

        print(
            f"Requested contracts: "
            f"{len(contracts):,}"
        )

        print(
            f"Collected contracts: "
            f"{prices['ticker'].nunique():,}"
        )

        print(
            f"Collected candles: "
            f"{len(prices):,}"
        )

        print(
            f"Valid bid/ask quotes: "
            f"{prices['valid_quote'].sum():,}"
        )

        print(
            f"Invalid bid/ask quotes: "
            f"{(~prices['valid_quote']).sum():,}"
        )

        print(
            f"Average spread: "
            f"{prices.loc[prices['valid_quote'], 'spread'].mean() * 100:.3f} cents"
        )

        print("\nPREDICTION MATCHING REPORT")
        print("=" * 60)

        print(
            f"Original predictions: "
            f"{len(predictions):,}"
        )

        print(
            f"Matched predictions: "
            f"{matched['price_matched'].sum():,}"
        )

        print(
            f"Unmatched predictions: "
            f"{(~matched['price_matched']).sum():,}"
        )

        print(
            f"Matching coverage: "
            f"{matched['price_matched'].mean():.2%}"
        )

        print(
            f"Valid YES entry observations: "
            f"{matched['valid_yes_entry'].eq(True).sum():,}"
        )

        print(
            f"Valid NO entry observations: "
            f"{matched['valid_no_entry'].eq(True).sum():,}"
        )

        print("\nMARKET PRICE SUMMARY")
        print("-" * 60)

        print(
            matched[[
                "yes_ask_close",
                "no_ask_close",
                "spread"
            ]].describe().to_string()
        )

        print("\nCANDLES PER CONTRACT")
        print("-" * 60)

        print(
            prices.groupby("ticker")
            .size()
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nSAMPLE MATCHED PREDICTIONS")
        print("-" * 60)

        print(
            matched.loc[
                matched["price_matched"],
                [
                    "timestamp",
                    "ticker",
                    "probability_ensemble",
                    "probability_xgboost",
                    "yes_ask_close",
                    "no_ask_close",
                    "target"
                ]
            ].tail(10).to_string(index=False)
        )

    def run(self):

        predictions = self.load_predictions()

        contracts = self.get_contracts(
            predictions
        )

        print(
            f"Historical cutoff: {self.cutoff}"
        )

        print(
            f"Holdout contracts: "
            f"{len(contracts):,}"
        )

        prices = self.download(contracts)

        prices = self.validate_prices(
            prices
        )

        prices.to_csv(
            self.directory /
            "holdout_contract_prices.csv",
            index=False
        )

        matched = self.match_predictions(
            predictions,
            prices
        )

        matched.to_csv(
            self.directory /
            "holdout_predictions_with_prices.csv",
            index=False
        )

        matched.loc[
            ~matched["price_matched"]
        ].to_csv(
            self.directory /
            "unmatched_predictions.csv",
            index=False
        )

        self.report(
            predictions,
            contracts,
            prices,
            matched
        )

        print("\nFILES SAVED")
        print("-" * 60)

        for path in sorted(
            self.directory.glob("*.csv")
        ):

            print(path)

        print(
            "\nHistorical pricing collection complete."
        )


if __name__ == "__main__":

    print("=" * 60)
    print("ETH KALSHI BOT - HISTORICAL PRICING")
    print("=" * 60)

    collector = KalshiPricing()

    collector.run()
