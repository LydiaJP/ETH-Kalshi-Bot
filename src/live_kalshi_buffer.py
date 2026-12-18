import time
import json
import math
import logging
import contextlib
import io

from pathlib import Path

import numpy as np
import pandas as pd

from src.kalshi_client import KalshiClient
from src.kalshi_pricing import KalshiPricing
from src.feature_engineering_v4 import (
    MarketAwareFeatureEngineering
)


class LiveKalshiBuffer(KalshiPricing):

    SERIES_TICKER = "KXETH15M"

    REFRESH_SECONDS = 5
    PUBLICATION_DELAY_SECONDS = 10

    EXPECTED_MARKET_FEATURES = 62

    def __init__(self):

        # Do not initialize the historical collector.
        # Its cache and historical cutoff are not needed.

        self.client = KalshiClient()

        self.engineer = (
            MarketAwareFeatureEngineering()
        )

        self.directory = Path(
            "data/live/kalshi"
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

        self.archive_directory = (
            self.directory / "contracts"
        )

        self.archive_directory.mkdir(
            parents=True,
            exist_ok=True
        )

        Path("logs").mkdir(exist_ok=True)

        self.logger = logging.getLogger(
            "live_kalshi_buffer"
        )

        self.logger.setLevel(logging.INFO)

        if not self.logger.handlers:

            handler = logging.FileHandler(
                "logs/live_kalshi_buffer.log"
            )

            handler.setFormatter(
                logging.Formatter(
                    "%(asctime)s | "
                    "%(levelname)s | %(message)s"
                )
            )

            self.logger.addHandler(handler)

        self.active_ticker = None
        self.active_contract = None

        self.candles = pd.DataFrame()
        self.features = pd.DataFrame()

        self.feature_columns = []

        self.last_refresh = None

        self.successful_updates = 0
        self.failed_updates = 0
        self.contracts_observed = set()

    @staticmethod
    def utc_now():

        return pd.Timestamp.now(tz="UTC")

    def completed_boundary(self):

        return (
            self.utc_now()
            - pd.Timedelta(
                seconds=self.PUBLICATION_DELAY_SECONDS
            )
        ).floor("min")

    @staticmethod
    def atomic_json(path, payload):

        temporary = path.with_suffix(".tmp")

        with open(
            temporary,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                payload,
                file,
                indent=2,
                allow_nan=False,
                default=str
            )

        temporary.replace(path)

    @staticmethod
    def atomic_csv(path, dataframe):

        temporary = path.with_suffix(".tmp")

        dataframe.to_csv(
            temporary,
            index=False
        )

        temporary.replace(path)

    def save_status(self, status):

        self.atomic_json(
            self.directory / "buffer_status.json",
            status
        )

    def invalidate_status(self, reason):

        self.save_status({
            "timestamp": self.utc_now().isoformat(),
            "ticker": self.active_ticker,
            "ready": False,
            "status": reason,
            "mode": "paper",
            "live_trading_enabled": False
        })

    def discover_contract(self):

        markets = self.client.get_active_markets()

        if not markets:

            return None

        # Keep a single validated V4 stream. Never copy a forecast to a peer.
        ticker = min(markets, key=lambda m: (
            m["ticker"] in getattr(self, "seen", ()), pd.Timestamp(m["close_time"]), m["ticker"]
        ))["ticker"]

        market = self.client.get_market(ticker)

        if not market:

            return None

        if market.get("ticker") != ticker:

            raise RuntimeError(
                "Unexpected market ticker."
            )

        start = pd.to_datetime(
            market.get("open_time"),
            utc=True
        )

        end = pd.to_datetime(
            market.get("close_time"),
            utc=True
        )

        if pd.isna(start) or pd.isna(end):

            raise RuntimeError(
                "Missing contract timestamps."
            )

        if end - start != pd.Timedelta(minutes=15):

            raise RuntimeError(
                "Unexpected contract duration."
            )

        if (
            start != start.floor("15min")
            or end != end.floor("15min")
        ):

            raise RuntimeError(
                "Contract boundaries are not aligned."
            )

        now = self.utc_now()

        if not start <= now < end:

            return None

        strike = self.parse_number(
            market.get("floor_strike")
        )

        if not math.isfinite(strike) or strike <= 0:

            return None

        return {
            "ticker": ticker,
            "contract_start": start,
            "contract_end": end,
            "strike_price": strike,
            "strike_type": market.get("strike_type"),
            "market_status": market.get("status")
        }

    def activate_contract(self, contract):

        ticker = contract["ticker"]

        if ticker != self.active_ticker:

            self.active_ticker = ticker

            self.active_contract = contract

            self.candles = pd.DataFrame()
            self.features = pd.DataFrame()

            self.feature_columns = []
            self.last_refresh = None

            self.contracts_observed.add(ticker)

            print("\n" + "=" * 65)
            print("NEW KALSHI CONTRACT")
            print("=" * 65)

            print(f"Ticker: {ticker}")

            print(
                f"Strike: "
                f"${contract['strike_price']:,.2f}"
            )

            print(
                f"Start: "
                f"{contract['contract_start']}"
            )

            print(
                f"End: "
                f"{contract['contract_end']}"
            )

        else:

            self.active_contract = contract

    def fetch_live_candlesticks(
        self,
        contract,
        boundary
    ):

        ticker = contract["ticker"]

        endpoint = (
            f"/series/{self.SERIES_TICKER}/"
            f"markets/{ticker}/candlesticks"
        )

        params = {
            "start_ts": int(
                contract[
                    "contract_start"
                ].timestamp()
            ),
            "end_ts": int(
                boundary.timestamp()
            ),
            "period_interval": 1
        }

        # Always retrieve fresh data.
        # Never use the historical response cache.

        response = self.client.get(
            endpoint,
            params=params
        )

        received_at = self.utc_now()

        if response.get("ticker") != ticker:

            raise RuntimeError(
                "Candlestick ticker mismatch."
            )

        raw_path = (
            self.archive_directory
            / f"{ticker}_raw.jsonl"
        )

        with open(
            raw_path,
            "a",
            encoding="utf-8"
        ) as file:

            file.write(
                json.dumps({
                    "received_at": (
                        received_at.isoformat()
                    ),
                    "requested_boundary": (
                        boundary.isoformat()
                    ),
                    "response": response
                }) + "\n"
            )

        return response, received_at

    def prepare_candles(
        self,
        contract,
        response,
        boundary
    ):

        # Reuse the original historical normalization.

        records = self.normalize_candlesticks(
            contract,
            response
        )

        if not records:

            return pd.DataFrame()

        df = pd.DataFrame(records)

        # Only completed, eligible contract minutes.

        df = df[
            (
                df["timestamp"]
                > contract["contract_start"]
            )
            & (
                df["timestamp"]
                <= boundary
            )
            & (
                df["timestamp"]
                < contract["contract_end"]
            )
        ].copy()

        if df.empty:

            return df

        # Reuse historical quote validation.

        df = self.validate_prices(df)

        df = df.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        if not (
            df["timestamp"]
            == df["timestamp"].dt.floor("min")
        ).all():

            raise RuntimeError(
                "Misaligned candle timestamps."
            )

        df["strike_price"] = (
            contract["strike_price"]
        )

        return df

    def validate_history(
        self,
        contract,
        candles,
        boundary
    ):

        expected = pd.date_range(
            start=(
                contract["contract_start"]
                + pd.Timedelta(minutes=1)
            ),
            end=boundary,
            freq="min"
        )

        received = pd.DatetimeIndex(
            candles["timestamp"]
        ) if not candles.empty else (
            pd.DatetimeIndex([], tz="UTC")
        )

        missing = expected.difference(received)

        unexpected = received.difference(expected)

        continuous = (
            received.equals(expected)
        )

        report = {
            "expected_candles": len(expected),
            "received_candles": len(received),
            "missing_candles": len(missing),
            "unexpected_candles": len(unexpected),
            "continuous_history": continuous,
            "missing_timestamps": [
                value.isoformat()
                for value in missing
            ]
        }

        if candles.empty:

            report["valid_latest_quote"] = False
            report["valid_market_inputs"] = False
            report["ready"] = False

            return report

        latest = candles.iloc[-1]

        report["valid_latest_quote"] = bool(
            latest["valid_quote"]
        )

        # Volume and open interest should be
        # nonnegative, finite values.

        market_inputs_valid = True

        for column in [
            "volume",
            "open_interest"
        ]:

            values = candles[column]

            if not (
                np.isfinite(values)
                & values.ge(0)
            ).all():

                market_inputs_valid = False

        # Trade prices can legitimately be missing
        # when no transactions occurred.

        for column in [
            "price_open",
            "price_high",
            "price_low",
            "price_close"
        ]:

            values = candles[column].dropna()

            if not values.between(0, 1).all():

                market_inputs_valid = False

        report["valid_market_inputs"] = (
            market_inputs_valid
        )

        report["ready"] = bool(
            len(expected) > 0
            and continuous
            and report["valid_latest_quote"]
            and market_inputs_valid
        )

        return report

    def build_live_market_features(
        self,
        candles
    ):

        # Reuse the exact V4 market feature method.
        # Suppress its historical progress messages.

        with contextlib.redirect_stdout(
            io.StringIO()
        ):

            features, columns = (
                self.engineer.build_market_features(
                    candles.copy()
                )
            )

        if len(columns) != (
            self.EXPECTED_MARKET_FEATURES
        ):

            raise RuntimeError(
                f"Expected "
                f"{self.EXPECTED_MARKET_FEATURES} "
                f"market features, received "
                f"{len(columns)}."
            )

        if len(columns) != len(set(columns)):

            raise RuntimeError(
                "Duplicate market feature names."
            )

        if len(features) != len(candles):

            raise RuntimeError(
                "Market feature row count mismatch."
            )

        if np.isinf(
            features[columns].to_numpy(
                dtype=float
            )
        ).any():

            raise RuntimeError(
                "Infinite market feature values."
            )

        # Preserve legitimate NaN values.
        # Do not replace them with zeros.

        features["strike_price"] = (
            self.active_contract["strike_price"]
        )

        features["contract_start"] = (
            self.active_contract["contract_start"]
        )

        features["contract_end"] = (
            self.active_contract["contract_end"]
        )

        return features, columns

    def save_data(
        self,
        candles,
        features,
        columns,
        status
    ):

        ticker = self.active_ticker

        self.atomic_csv(
            self.directory
            / "latest_candles.csv",
            candles
        )

        self.atomic_csv(
            self.directory
            / "latest_market_features.csv",
            features
        )

        self.atomic_csv(
            self.directory
            / "market_feature_columns.csv",
            pd.DataFrame({
                "feature": columns
            })
        )

        self.atomic_csv(
            self.archive_directory
            / f"{ticker}_candles.csv",
            candles
        )

        self.atomic_csv(
            self.archive_directory
            / f"{ticker}_features.csv",
            features
        )

        # Publish readiness only after all
        # corresponding data files are saved.

        self.save_status(status)

    def refresh(self):

        contract = self.discover_contract()

        if contract is None:

            self.invalidate_status(
                "WAITING_FOR_MARKET"
            )

            self.last_refresh = None

            return None

        self.activate_contract(contract)

        boundary = self.completed_boundary()

        if boundary <= contract["contract_start"]:

            self.invalidate_status(
                "WAITING_FOR_FIRST_CANDLE"
            )

            return None

        if boundary >= contract["contract_end"]:

            self.invalidate_status(
                "WAITING_FOR_NEXT_CONTRACT"
            )

            return None

        refresh_key = (
            contract["ticker"],
            boundary
        )

        if refresh_key == self.last_refresh:

            return None

        self.invalidate_status(
            "REFRESHING"
        )

        response, received_at = (
            self.fetch_live_candlesticks(
                contract,
                boundary
            )
        )

        candles = self.prepare_candles(
            contract,
            response,
            boundary
        )

        quality = self.validate_history(
            contract,
            candles,
            boundary
        )

        if not quality["ready"]:

            status = {
                "timestamp": (
                    self.utc_now().isoformat()
                ),
                "ticker": contract["ticker"],
                "completed_boundary": (
                    boundary.isoformat()
                ),
                **quality,
                "status": "WAITING_FOR_COMPLETE_DATA",
                "mode": "paper",
                "live_trading_enabled": False
            }

            self.save_status(status)

            print(
                "WAITING_FOR_COMPLETE_DATA | "
                f"Expected: "
                f"{quality['expected_candles']} | "
                f"Received: "
                f"{quality['received_candles']} | "
                f"Missing: "
                f"{quality['missing_candles']}"
            )

            # Retry this minute instead of marking
            # an incomplete refresh as successful.

            return None

        features, columns = (
            self.build_live_market_features(
                candles
            )
        )

        now = self.utc_now()

        # Reject results if the contract expired
        # or the completed-minute boundary changed
        # during collection.

        if (
            now >= contract["contract_end"]
            or self.completed_boundary() != boundary
        ):

            self.invalidate_status(
                "BOUNDARY_CHANGED_DURING_REFRESH"
            )

            return None

        latest = candles.iloc[-1]

        latest_features = features.iloc[-1]

        status = {
            "timestamp": now.isoformat(),
            "received_at": received_at.isoformat(),
            "ticker": contract["ticker"],
            "contract_start": (
                contract["contract_start"].isoformat()
            ),
            "contract_end": (
                contract["contract_end"].isoformat()
            ),
            "strike_price": (
                contract["strike_price"]
            ),
            "completed_boundary": (
                boundary.isoformat()
            ),
            "latest_candle": (
                latest["timestamp"].isoformat()
            ),
            "minutes_remaining": float(
                latest["minutes_remaining"]
            ),
            "market_probability": float(
                latest["market_midpoint"]
            ),
            "yes_bid": float(
                latest["yes_bid_close"]
            ),
            "yes_ask": float(
                latest["yes_ask_close"]
            ),
            "no_bid": float(
                latest["no_bid_close"]
            ),
            "no_ask": float(
                latest["no_ask_close"]
            ),
            "spread": float(
                latest["spread"]
            ),
            "volume": float(
                latest["volume"]
            ),
            "open_interest": float(
                latest["open_interest"]
            ),
            "market_features": len(columns),
            "latest_missing_features": int(
                latest_features[columns]
                .isna()
                .sum()
            ),
            **quality,
            "status": "READY",
            "mode": "paper",
            "live_trading_enabled": False
        }

        self.save_data(
            candles,
            features,
            columns,
            status
        )

        self.candles = candles
        self.features = features
        self.feature_columns = columns

        self.last_refresh = refresh_key

        self.successful_updates += 1

        self.logger.info(
            "Ready | %s | Candles %s | "
            "Features %s | Probability %.4f",
            contract["ticker"],
            len(candles),
            len(columns),
            status["market_probability"]
        )

        return status

    def get_candles(self):

        return self.candles.copy()

    def get_features(self):

        return self.features.copy()

    def display_status(self, status):

        print("\n" + "=" * 65)
        print("LIVE KALSHI BUFFER STATUS")
        print("=" * 65)

        print(
            f"UTC: {status['timestamp']}"
        )

        print(
            f"Ticker: {status['ticker']}"
        )

        print(
            f"Strike: "
            f"${status['strike_price']:,.2f}"
        )

        print(
            f"Latest candle: "
            f"{status['latest_candle']}"
        )

        print(
            f"Minutes remaining at candle: "
            f"{status['minutes_remaining']:.0f}"
        )

        print("-" * 65)

        print(
            f"Expected candles: "
            f"{status['expected_candles']}"
        )

        print(
            f"Received candles: "
            f"{status['received_candles']}"
        )

        print(
            f"Missing candles: "
            f"{status['missing_candles']}"
        )

        print(
            f"Continuous history: "
            f"{status['continuous_history']}"
        )

        print("-" * 65)

        print(
            f"YES bid/ask: "
            f"{status['yes_bid']:.4f} / "
            f"{status['yes_ask']:.4f}"
        )

        print(
            f"NO bid/ask: "
            f"{status['no_bid']:.4f} / "
            f"{status['no_ask']:.4f}"
        )

        print(
            f"Market probability: "
            f"{status['market_probability']:.2%}"
        )

        print(
            f"Spread: "
            f"{status['spread'] * 100:.2f} cents"
        )

        print(
            f"Minute volume: "
            f"{status['volume']:,.2f}"
        )

        print(
            f"Open interest: "
            f"{status['open_interest']:,.2f}"
        )

        print("-" * 65)

        print(
            f"Market features: "
            f"{status['market_features']}"
        )

        print(
            f"Latest missing feature values: "
            f"{status['latest_missing_features']}"
        )

        print(
            f"Market feature buffer ready: "
            f"{status['ready']}"
        )

        print("Live trading enabled: False")

    def run(self):

        print("=" * 65)
        print("ETH KALSHI BOT - LIVE KALSHI BUFFER")
        print("=" * 65)

        print("Mode: PAPER / READ ONLY")

        print(
            f"Series: {self.SERIES_TICKER}"
        )

        print(
            f"Refresh: "
            f"{self.REFRESH_SECONDS} seconds"
        )

        print(
            f"Publication delay: "
            f"{self.PUBLICATION_DELAY_SECONDS} seconds"
        )

        print(
            f"Expected market features: "
            f"{self.EXPECTED_MARKET_FEATURES}"
        )

        print("Press Ctrl+C to stop.")

        try:

            while True:

                started = time.monotonic()

                try:

                    status = self.refresh()

                    if status is not None:

                        self.display_status(status)

                except Exception as error:

                    self.failed_updates += 1

                    self.last_refresh = None

                    self.invalidate_status(
                        f"DATA_ERROR: {error}"
                    )

                    self.logger.exception(
                        "Kalshi buffer refresh failed"
                    )

                    print(
                        f"KALSHI BUFFER ERROR: {error}"
                    )

                elapsed = (
                    time.monotonic() - started
                )

                time.sleep(
                    max(
                        1,
                        self.REFRESH_SECONDS - elapsed
                    )
                )

        except KeyboardInterrupt:

            print(
                "\nStopping live Kalshi buffer."
            )

        finally:

            self.invalidate_status("STOPPED")

            self.client.session.close()

            print("=" * 65)

            print(
                f"Successful updates: "
                f"{self.successful_updates}"
            )

            print(
                f"Failed updates: "
                f"{self.failed_updates}"
            )

            print(
                f"Contracts observed: "
                f"{len(self.contracts_observed)}"
            )

            print("Live trading enabled: False")
            print("Kalshi buffer stopped.")


if __name__ == "__main__":

    buffer = LiveKalshiBuffer()

    buffer.run()
