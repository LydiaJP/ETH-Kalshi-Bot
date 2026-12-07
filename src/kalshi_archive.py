import json
import time
from pathlib import Path

import pandas as pd

from src.kalshi_history import KalshiHistory


class KalshiArchive(KalshiHistory):

    def __init__(self):

        super().__init__()

        self.archive_directory = (
            self.directory / "archive_67d"
        )

        self.output_directory = (
            self.directory / "combined"
        )

        self.output_directory.mkdir(
            parents=True,
            exist_ok=True
        )

    def get_coinbase_date_range(self):

        candles = pd.read_csv(
            "data/ETH_1m.csv",
            usecols=["timestamp"]
        )

        timestamps = pd.to_datetime(
            candles["timestamp"],
            utc=True
        )

        start = timestamps.min()

        end = (
            timestamps.max() +
            pd.Timedelta(minutes=1)
        )

        return start, end

    def get_cutoff(self):

        response = self.client.get(
            "/historical/cutoff"
        )

        return pd.to_datetime(
            response["market_settled_ts"],
            utc=True
        )

    def download_archive(self, start, end):

        markets = []
        cursor = None
        seen_cursors = set()
        page = 0

        previous_oldest = None
        descending_order = True

        print(f"Requested start: {start}")
        print(f"Requested end: {end}")

        while True:

            params = {
                "series_ticker": "KXETH15M",
                "limit": 100
            }

            if cursor:
                params["cursor"] = cursor

            response = self.client.get(
                "/historical/markets",
                params=params
            )

            batch = response.get(
                "markets", []
            )

            if not batch:
                break

            page += 1

            batch_dates = []

            for market in batch:

                close_time = pd.to_datetime(
                    market.get("close_time"),
                    utc=True,
                    errors="coerce"
                )

                if pd.isna(close_time):
                    continue

                batch_dates.append(close_time)

                if start <= close_time <= end:

                    markets.append(market)

            if batch_dates:

                oldest = min(batch_dates)
                newest = max(batch_dates)

                if any(
                    a < b for a, b in zip(
                        batch_dates,
                        batch_dates[1:]
                    )
                ):
                    descending_order = False

                if (
                    previous_oldest is not None
                    and newest > previous_oldest
                ):
                    descending_order = False

                previous_oldest = oldest

                print(
                    f"Page {page} | "
                    f"Collected: {len(markets):,} | "
                    f"Oldest: {oldest}"
                )

                # Stop after passing our Coinbase
                # history, provided the observed
                # pagination order is descending.
                if (
                    newest < start
                    and descending_order
                ):

                    print(
                        "Reached beginning of "
                        "Coinbase historical data."
                    )

                    break

            cursor = response.get("cursor")

            if not cursor:
                break

            if cursor in seen_cursors:

                raise RuntimeError(
                    "Repeated historical cursor."
                )

            seen_cursors.add(cursor)

            time.sleep(0.3)

        return markets

    def load_existing_markets(self):

        path = (
            self.archive_directory /
            "settled_markets_raw.json"
        )

        if not path.exists():

            raise FileNotFoundError(
                f"Backup not found: {path}"
            )

        with open(
            path,
            "r",
            encoding="utf-8"
        ) as file:

            return json.load(file)

    def merge_markets(
        self, existing, archived
    ):

        merged = {}
        conflicts = []

        for market in archived + existing:

            ticker = market.get("ticker")

            if not ticker:
                continue

            if ticker in merged:

                previous = merged[ticker]

                for field in [
                    "result",
                    "floor_strike",
                    "expiration_value",
                    "open_time",
                    "close_time"
                ]:

                    old = previous.get(field)
                    new = market.get(field)

                    if (
                        old is not None
                        and new is not None
                        and str(old) != str(new)
                    ):

                        conflicts.append({
                            "ticker": ticker,
                            "field": field,
                            "archive_value": old,
                            "existing_value": new
                        })

                # Preserve non-null fields from
                # both copies of the contract.
                merged[ticker].update({
                    key: value
                    for key, value in market.items()
                    if value is not None
                })

            else:

                merged[ticker] = market.copy()

        conflict_path = (
            self.output_directory /
            "duplicate_conflicts.json"
        )

        with open(
            conflict_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                conflicts,
                file,
                indent=2
            )

        print(
            f"Duplicate field conflicts: "
            f"{len(conflicts):,}"
        )

        if conflicts:

            raise RuntimeError(
                "Conflicting historical records. "
                "Inspect duplicate_conflicts.json "
                "before continuing."
            )

        return list(merged.values())

    def normalize_combined(self, markets):

        df = self.normalize(markets)

        if df.empty:
            return df

        raw = pd.DataFrame(markets)

        additional_columns = [
            "ticker",
            "settlement_ts",
            "settlement_value_dollars",
            "expected_expiration_time",
            "created_time"
        ]

        for column in additional_columns:

            if column not in raw.columns:
                raw[column] = None

        raw = raw[
            additional_columns
        ].drop_duplicates("ticker")

        df = df.merge(
            raw,
            on="ticker",
            how="left",
            validate="one_to_one"
        )

        for column in [
            "settlement_ts",
            "expected_expiration_time",
            "created_time"
        ]:

            df[column] = pd.to_datetime(
                df[column],
                utc=True,
                errors="coerce"
            )

        df["settlement_value_dollars"] = (
            pd.to_numeric(
                df["settlement_value_dollars"],
                errors="coerce"
            )
        )

        df["duration_minutes"] = (
            (
                df["close_time"] -
                df["open_time"]
            ).dt.total_seconds() / 60
        )

        return df.sort_values(
            "close_time"
        ).reset_index(drop=True)

    def validate_outcomes(self, df):

        valid = df[
            df["expiration_value"].notna()
            & df["strike_price"].notna()
            & (
                df["strike_type"] ==
                "greater_or_equal"
            )
        ].copy()

        valid["calculated_target"] = (
            valid["expiration_value"] >=
            valid["strike_price"]
        ).astype(int)

        valid["outcome_agreement"] = (
            valid["calculated_target"] ==
            valid["target"]
        ).astype(int)

        mismatches = valid[
            valid["outcome_agreement"] == 0
        ]

        print("\nOUTCOME VALIDATION")
        print("-" * 60)

        print(
            f"Verifiable contracts: "
            f"{len(valid):,}"
        )

        if not valid.empty:

            print(
                f"Settlement rule agreement: "
                f"{valid['outcome_agreement'].mean():.2%}"
            )

        print(
            f"Outcome mismatches: "
            f"{len(mismatches):,}"
        )

        print(
            f"Equal strike and expiration prices: "
            f"{(valid['expiration_value'] == valid['strike_price']).sum():,}"
        )

        mismatches.to_csv(
            self.output_directory /
            "outcome_mismatches.csv",
            index=False
        )

        payout_rows = df[
            df["settlement_value_dollars"].notna()
        ]

        payout_mismatches = (
            payout_rows["settlement_value_dollars"]
            != payout_rows["target"]
        ).sum()

        print(
            f"Available payout values: "
            f"{len(payout_rows):,}"
        )

        print(
            f"Payout mismatches: "
            f"{payout_mismatches:,}"
        )

    def check_coverage(self, df, start, end):

        first_boundary = start.ceil("15min")
        last_boundary = end.floor("15min")

        expected = pd.date_range(
            start=first_boundary,
            end=last_boundary,
            freq="15min"
        )

        observed = pd.DatetimeIndex(
            df["close_time"].unique()
        )

        matched = expected.intersection(
            observed
        )

        missing = expected.difference(
            observed
        )

        print("\nHISTORICAL COVERAGE")
        print("-" * 60)

        print(
            f"Expected contract boundaries: "
            f"{len(expected):,}"
        )

        print(
            f"Observed boundaries: "
            f"{len(matched):,}"
        )

        print(
            f"Missing boundaries: "
            f"{len(missing):,}"
        )

        if len(expected):

            print(
                f"Coverage: "
                f"{len(matched) / len(expected):.2%}"
            )

        pd.DataFrame({
            "missing_close_time": missing
        }).to_csv(
            self.output_directory /
            "missing_contracts.csv",
            index=False
        )

    def run(self):

        start, end = (
            self.get_coinbase_date_range()
        )

        cutoff = self.get_cutoff()

        print("\nARCHIVE CUTOFF")
        print("-" * 60)
        print(cutoff)

        existing = self.load_existing_markets()

        print(
            f"\nExisting contracts: "
            f"{len(existing):,}"
        )

        archived = self.download_archive(
            start=start,
            end=min(end, cutoff)
        )

        with open(
            self.output_directory /
            "archived_markets_raw.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                archived,
                file,
                indent=2
            )

        merged = self.merge_markets(
            existing,
            archived
        )

        df = self.normalize_combined(
            merged
        )

        if df.empty:

            raise RuntimeError(
                "No usable combined contracts."
            )

        with open(
            self.output_directory /
            "combined_markets_raw.json",
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                merged,
                file,
                indent=2
            )

        df.to_csv(
            self.output_directory /
            "combined_markets.csv",
            index=False
        )

        print("\nCOMBINED KALSHI REPORT")
        print("=" * 60)

        print(
            f"Existing markets: "
            f"{len(existing):,}"
        )

        print(
            f"Archived markets: "
            f"{len(archived):,}"
        )

        print(
            f"Duplicates removed: "
            f"{len(existing) + len(archived) - len(merged):,}"
        )

        print(
            f"Total usable contracts: "
            f"{len(df):,}"
        )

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
            f"Available expiration prices: "
            f"{df['expiration_value'].notna().sum():,}"
        )

        print(
            f"Available settlement timestamps: "
            f"{df['settlement_ts'].notna().sum():,}"
        )

        print("\nCONTRACT DURATIONS")
        print("-" * 60)

        print(
            df["duration_minutes"]
            .value_counts()
            .sort_index()
            .to_string()
        )

        self.validate_outcomes(df)

        self.check_coverage(
            df,
            start,
            end
        )

        comparison = self.compare_coinbase(df)

        if not comparison.empty:

            comparison.to_csv(
                self.output_directory /
                "settlement_comparison.csv",
                index=False
            )

            print(
                "\nFULL COINBASE VS KALSHI COMPARISON"
            )

            print("-" * 60)

            print(
                f"Matched contracts: "
                f"{len(comparison):,}"
            )

            print(
                f"Original label agreement: "
                f"{comparison['original_agreement'].mean():.2%}"
            )

            print(
                f"Coinbase direction agreement: "
                f"{comparison['coinbase_agreement'].mean():.2%}"
            )

            print(
                f"Actual strike agreement: "
                f"{comparison['strike_agreement'].mean():.2%}"
            )

            print(
                f"Mean absolute opening difference: "
                f"${comparison['opening_price_difference'].abs().mean():.4f}"
            )

            print(
                f"Original label mismatches: "
                f"{(comparison['original_agreement'] == 0).sum():,}"
            )

        print("\nFILES SAVED")
        print("-" * 60)

        for path in sorted(
            self.output_directory.iterdir()
        ):

            print(path)

        print(
            "\nHistorical archive collection complete."
        )


if __name__ == "__main__":

    print("=" * 60)
    print("ETH KALSHI BOT - HISTORICAL ARCHIVE")
    print("=" * 60)

    collector = KalshiArchive()
    collector.run()
