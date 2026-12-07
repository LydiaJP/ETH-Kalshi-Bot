import json
import time
from pathlib import Path

import pandas as pd

from src.kalshi_client import KalshiClient


class KalshiHistory:

    def __init__(self):

        self.client = KalshiClient()

        self.directory = Path("data/kalshi")

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def download_settled_markets(
        self,
        days=7
    ):

        end = pd.Timestamp.now(tz="UTC")

        start = end - pd.Timedelta(days=days)

        markets = []
        cursor = None
        seen_cursors = set()
        page = 0

        print(f"Start: {start}")
        print(f"End: {end}")

        while True:

            params = {
                "series_ticker": "KXETH15M",
                "status": "settled",
                "min_close_ts": int(start.timestamp()),
                "max_close_ts": int(end.timestamp()),
                "limit": 100
            }

            if cursor:
                params["cursor"] = cursor

            response = self.client.get(
                "/markets",
                params=params
            )

            batch = response.get("markets", [])

            markets.extend(batch)

            page += 1

            print(
                f"Page {page} | "
                f"Downloaded: {len(markets):,}"
            )

            cursor = response.get("cursor")

            if not cursor:
                break

            if cursor in seen_cursors:
                raise RuntimeError(
                    "Repeated pagination cursor."
                )

            seen_cursors.add(cursor)

            time.sleep(0.3)

        return markets

    def normalize(self, markets):

        records = []

        for market in markets:

            result = str(
                market.get("result", "")
            ).lower()

            if result not in ["yes", "no"]:
                continue

            records.append({

                "ticker": market.get("ticker"),

                "open_time": market.get("open_time"),

                "close_time": market.get("close_time"),

                "strike_price": market.get(
                    "floor_strike"
                ),

                "strike_type": market.get(
                    "strike_type"
                ),

                "result": result,

                "target": int(result == "yes"),

                "expiration_value": market.get(
                    "expiration_value"
                ),

                "settlement_value": market.get(
                    "settlement_value"
                ),

                "volume": market.get(
                    "volume_fp"
                ),

                "open_interest": market.get(
                    "open_interest_fp"
                ),

                "status": market.get("status"),

                "rules_primary": market.get(
                    "rules_primary"
                )

            })

        df = pd.DataFrame(records)

        if df.empty:
            return df

        for column in [
            "open_time",
            "close_time"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True,
                errors="coerce"
            )

        for column in [
            "strike_price",
            "expiration_value",
            "settlement_value",
            "volume",
            "open_interest"
        ]:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        df = (
            df.drop_duplicates("ticker")
            .dropna(subset=[
                "open_time",
                "close_time",
                "strike_price"
            ])
            .sort_values("close_time")
            .reset_index(drop=True)
        )

        return df

    def compare_coinbase(self, markets):

        candles = pd.read_csv(
            "data/ETH_1m.csv"
        )

        candles["timestamp"] = pd.to_datetime(
            candles["timestamp"],
            utc=True
        )

        candles = (
            candles
            .drop_duplicates("timestamp")
            .set_index("timestamp")
            .sort_index()
        )

        # Shift timestamps to candle completion.
        candles.index += pd.Timedelta(minutes=1)

        prices = candles["close"]

        comparison = markets.copy()

        comparison["coinbase_open"] = (
            prices.reindex(
                comparison["open_time"]
            ).to_numpy()
        )

        comparison["coinbase_close"] = (
            prices.reindex(
                comparison["close_time"]
            ).to_numpy()
        )

        comparison = comparison.dropna(
            subset=[
                "coinbase_open",
                "coinbase_close"
            ]
        ).copy()

        if comparison.empty:
            print("No overlapping Coinbase data.")
            return comparison

        # Original model's training target.
        comparison["original_proxy"] = (
            comparison["coinbase_close"] >
            comparison["coinbase_open"]
        ).astype(int)

        # Coinbase direction with Kalshi tie rule.
        comparison["coinbase_proxy"] = (
            comparison["coinbase_close"] >=
            comparison["coinbase_open"]
        ).astype(int)

        # Coinbase close versus actual Kalshi strike.
        comparison["strike_proxy"] = (
            comparison["coinbase_close"].round(2) >=
            comparison["strike_price"]
        ).astype(int)

        comparison["opening_price_difference"] = (
            comparison["coinbase_open"] -
            comparison["strike_price"]
        )

        comparison["original_agreement"] = (
            comparison["original_proxy"] ==
            comparison["target"]
        ).astype(int)

        comparison["coinbase_agreement"] = (
            comparison["coinbase_proxy"] ==
            comparison["target"]
        ).astype(int)

        comparison["strike_agreement"] = (
            comparison["strike_proxy"] ==
            comparison["target"]
        ).astype(int)

        return comparison

    def run(self, days=7):

        markets = self.download_settled_markets(
            days=days
        )

        raw_path = (
            self.directory /
            "settled_markets_raw.json"
        )

        with open(
            raw_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                markets,
                file,
                indent=2
            )

        df = self.normalize(markets)

        if df.empty:

            print(
                "\nNo usable settled markets found."
            )

            if markets:

                print(
                    json.dumps(
                        markets[0],
                        indent=2
                    )
                )

            return

        df.to_csv(
            self.directory /
            "settled_markets.csv",
            index=False
        )

        print("\nKALSHI SETTLEMENT REPORT")
        print("-" * 55)

        print(f"Raw markets: {len(markets):,}")

        print(f"Usable markets: {len(df):,}")

        print(
            f"YES outcomes: "
            f"{(df['target'] == 1).sum():,}"
        )

        print(
            f"NO outcomes: "
            f"{(df['target'] == 0).sum():,}"
        )

        print(
            f"YES percentage: "
            f"{df['target'].mean():.2%}"
        )

        print(
            f"First contract: "
            f"{df['open_time'].min()}"
        )

        print(
            f"Last contract: "
            f"{df['close_time'].max()}"
        )

        print(
            f"Available expiration values: "
            f"{df['expiration_value'].notna().sum():,}"
        )

        print(
            f"Available settlement values: "
            f"{df['settlement_value'].notna().sum():,}"
        )

        print("\nSAMPLE SETTLED MARKETS")
        print("-" * 55)

        print(df[[
            "ticker",
            "strike_price",
            "expiration_value",
            "settlement_value",
            "result"
        ]].tail(10).to_string(index=False))

        comparison = self.compare_coinbase(df)

        if not comparison.empty:

            comparison.to_csv(
                self.directory /
                "settlement_comparison.csv",
                index=False
            )

            print("\nCOINBASE VS KALSHI COMPARISON")
            print("-" * 55)

            print(
                f"Matched contracts: "
                f"{len(comparison):,}"
            )

            print(
                f"Original training label agreement: "
                f"{comparison['original_agreement'].mean():.2%}"
            )

            print(
                f"Coinbase direction agreement: "
                f"{comparison['coinbase_agreement'].mean():.2%}"
            )

            print(
                f"Actual strike proxy agreement: "
                f"{comparison['strike_agreement'].mean():.2%}"
            )

            difference = comparison[
                "opening_price_difference"
            ]

            print(
                f"Mean opening price difference: "
                f"${difference.mean():.4f}"
            )

            print(
                f"Mean absolute price difference: "
                f"${difference.abs().mean():.4f}"
            )

            print(
                f"Maximum absolute price difference: "
                f"${difference.abs().max():.4f}"
            )

            mismatches = comparison[
                comparison["original_agreement"] == 0
            ]

            print(
                f"Original training label mismatches: "
                f"{len(mismatches):,}"
            )

            print("\nSAMPLE MISMATCHES")
            print("-" * 55)

            print(mismatches[[
                "ticker",
                "strike_price",
                "coinbase_open",
                "coinbase_close",
                "result",
                "original_proxy"
            ]].head(10).to_string(index=False))

        print("\nFILES SAVED")
        print("-" * 55)

        print("data/kalshi/settled_markets_raw.json")
        print("data/kalshi/settled_markets.csv")

        if not comparison.empty:

            print(
                "data/kalshi/"
                "settlement_comparison.csv"
            )

        print("\nKalshi history collection complete.")


if __name__ == "__main__":

    print("=" * 60)
    print("ETH KALSHI BOT - SETTLEMENT HISTORY")
    print("=" * 60)

    collector = KalshiHistory()
    collector.run(days=180)
