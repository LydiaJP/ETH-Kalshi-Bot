import math
import json
from pathlib import Path

import pandas as pd
import yaml


class RiskEngine:

    STRATEGIES = {
        "B1": {
            "name": "Adaptive",
            "sizing": "adaptive"
        },
        "B2": {
            "name": "Fixed Budget",
            "sizing": "fixed_budget"
        },
        "B3": {
            "name": "Single Contract",
            "sizing": "single_contract"
        }
    }

    MODEL = "Market Correction"

    MINIMUM_PROBABILITY = 0.50
    MINIMUM_EDGE = 0.10
    SLIPPAGE = 0.01
    FEE_RATE = 0.07

    MAX_PREDICTION_AGE = 30
    MAX_EXECUTION_AGE = 30

    EPSILON = 1e-9

    def __init__(self):

        with open(
            "config.yaml",
            "r",
            encoding="utf-8"
        ) as file:

            self.config = yaml.safe_load(file)

        bot = self.config["bot"]
        account = self.config["account"]
        risk = self.config["risk"]

        if bot["mode"] != "paper":

            raise RuntimeError(
                "Risk engine requires paper mode."
            )

        if bot["live_trading_enabled"] is not False:

            raise RuntimeError(
                "Live trading must remain disabled."
            )

        if risk["martingale_enabled"] is not False:

            raise RuntimeError(
                "Martingale must remain disabled."
            )

        self.starting_balance = float(
            account["starting_balance"]
        )

        self.target_balance = float(
            account["target_balance"]
        )

        self.stop_at_target = account.get(
            "stop_at_target", True
        )

        self.max_trade = float(
            risk["max_trade_amount"]
        )

        self.max_daily_loss = float(
            risk["max_daily_loss"]
        )

        self.max_total_loss = float(
            risk["max_total_loss"]
        )

        self.max_open_positions = int(
            risk["max_open_positions"]
        )

        self.minimum_balance = (
            self.starting_balance
            - self.max_total_loss
        )

        self.validate_configuration()

        self.directory = Path(
            "data/live/risk"
        )

        self.directory.mkdir(
            parents=True,
            exist_ok=True
        )

    # =========================================
    # 1. CONFIGURATION AND UTILITIES
    # =========================================

    def validate_configuration(self):

        values = [
            self.starting_balance,
            self.target_balance,
            self.max_trade,
            self.max_daily_loss,
            self.max_total_loss
        ]

        if not all(
            math.isfinite(v) and v > 0
            for v in values
        ):

            raise RuntimeError(
                "Invalid risk configuration."
            )

        if self.target_balance <= (
            self.starting_balance
        ):

            raise RuntimeError(
                "Target must exceed starting balance."
            )

        if self.minimum_balance < 0:

            raise RuntimeError(
                "Invalid minimum account balance."
            )

        if self.max_open_positions != 1:

            raise RuntimeError(
                "V4 requires one open position "
                "per account."
            )

    @staticmethod
    def utc_now():

        return pd.Timestamp.now(tz="UTC")

    @staticmethod
    def parse_time(value):

        timestamp = pd.Timestamp(value)

        if pd.isna(timestamp):

            raise ValueError(
                "Missing timestamp."
            )

        if timestamp.tzinfo is None:

            raise ValueError(
                "Timestamp must be timezone-aware."
            )

        return timestamp.tz_convert("UTC")

    @staticmethod
    def valid_probability(value):

        try:

            value = float(value)

            return (
                math.isfinite(value)
                and 0 <= value <= 1
            )

        except (TypeError, ValueError):

            return False

    @staticmethod
    def valid_price(value):

        try:

            value = float(value)

            return (
                math.isfinite(value)
                and 0 < value < 1
            )

        except (TypeError, ValueError):

            return False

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
                indent=4,
                default=str,
                allow_nan=False
            )

        temporary.replace(path)

    @staticmethod
    def reject(reason, **details):

        return {
            "approved": False,
            "action": "NO TRADE",
            "reason": reason,
            "mode": "paper",
            "live_trading_enabled": False,
            **details
        }

    # =========================================
    # 2. FEE CALCULATION
    # =========================================

    def calculate_fee(self, quantity, price):

        if not isinstance(quantity, int):

            raise ValueError(
                "Quantity must be an integer."
            )

        if quantity < 0:

            raise ValueError(
                "Quantity cannot be negative."
            )

        if not self.valid_price(price):

            raise ValueError(
                "Invalid contract price."
            )

        raw_fee = (
            self.FEE_RATE
            * quantity
            * price
            * (1 - price)
        )

        return math.ceil(
            raw_fee * 100 - 1e-10
        ) / 100

    # =========================================
    # 3. EXPECTED VALUE CALCULATION
    # =========================================

    def calculate_expected_value(
        self,
        probability,
        price,
        quantity=1
    ):

        if not self.valid_probability(
            probability
        ):

            raise ValueError(
                "Invalid outcome probability."
            )

        if quantity < 1:

            raise ValueError(
                "Quantity must be positive."
            )

        fee = self.calculate_fee(
            quantity,
            price
        )

        cost = quantity * price + fee

        expected_payout = (
            quantity * probability
        )

        expected_profit = (
            expected_payout - cost
        )

        edge = expected_profit / quantity

        return {
            "probability": probability,
            "price": price,
            "quantity": quantity,
            "fee": fee,
            "cost": cost,
            "expected_payout": expected_payout,
            "expected_profit": expected_profit,
            "net_edge": edge,
            "expected_roi": (
                expected_profit / cost
            ),
            "maximum_loss": cost,
            "maximum_profit": quantity - cost
        }

    # =========================================
    # 4. EVALUATE INDIVIDUAL SIDES
    # =========================================

    def evaluate_side(
        self,
        side,
        probability,
        price
    ):

        if not self.valid_price(price):

            return self.reject(
                "INVALID_PRICE",
                side=side
            )

        if not self.valid_probability(
            probability
        ):

            return self.reject(
                "INVALID_PROBABILITY",
                side=side
            )

        values = self.calculate_expected_value(
            float(probability),
            float(price)
        )

        if probability < (
            self.MINIMUM_PROBABILITY
        ):

            return self.reject(
                "PROBABILITY_BELOW_THRESHOLD",
                side=side,
                **values
            )

        if values["net_edge"] < (
            self.MINIMUM_EDGE - self.EPSILON
        ):

            return self.reject(
                "INSUFFICIENT_EXPECTED_EDGE",
                side=side,
                **values
            )

        return {
            "approved": True,
            "side": side,
            "action": f"BUY {side}",
            "reason": "EDGE_REQUIREMENTS_MET",
            **values
        }

    # =========================================
    # 5. VALIDATE LIVE PREDICTION
    # =========================================

    def validate_prediction(
        self,
        prediction,
        now
    ):

        if prediction.get("ready") is not True:

            return "PREDICTION_NOT_READY"

        if prediction.get(
            "prediction_parity_passed"
        ) is not True:

            return "PREDICTION_PARITY_NOT_PASSED"

        if prediction.get("mode") != "paper":

            return "INVALID_TRADING_MODE"

        if prediction.get(
            "live_trading_enabled"
        ) is not False:

            return "LIVE_TRADING_BLOCKED"

        if prediction.get(
            "research_model"
        ) != self.MODEL:

            return "INCORRECT_RESEARCH_MODEL"

        ticker = prediction.get("ticker", "")

        if not isinstance(ticker, str):

            return "INVALID_TICKER"

        if not ticker.startswith("KXETH15M-"):

            return "INVALID_CONTRACT_SERIES"

        decision = self.parse_time(
            prediction["decision_time"]
        )

        generated = self.parse_time(
            prediction["timestamp"]
        )

        start = self.parse_time(
            prediction["contract_start"]
        )

        end = self.parse_time(
            prediction["contract_end"]
        )

        if not (
            start < decision
            <= generated <= now < end
        ):

            return "INVALID_PREDICTION_WINDOW"

        if end - start != pd.Timedelta(
            minutes=15
        ):

            return "INVALID_CONTRACT_DURATION"

        if decision != decision.floor("min"):

            return "INVALID_DECISION_ALIGNMENT"

        if (
            now - decision
        ).total_seconds() > self.MAX_PREDICTION_AGE:

            return "STALE_PREDICTION"

        if not self.valid_probability(
            prediction[
                "probability_market_correction"
            ]
        ):

            return "INVALID_MODEL_PROBABILITY"

        if not self.valid_price(
            prediction["yes_ask"]
        ):

            return "INVALID_YES_ASK"

        if not self.valid_price(
            prediction["no_ask"]
        ):

            return "INVALID_NO_ASK"

        if (
            float(prediction["yes_ask"])
            + float(prediction["no_ask"])
            < 1 - self.EPSILON
        ):

            return "CROSSED_MARKET_QUOTES"

        return None

    # =========================================
    # 6. GENERATE FIRST QUALIFYING SIGNAL
    # =========================================

    def create_signal(
        self,
        prediction,
        now=None
    ):

        now = (
            self.utc_now()
            if now is None
            else self.parse_time(now)
        )

        try:

            error = self.validate_prediction(
                prediction,
                now
            )

        except (
            KeyError,
            ValueError,
            TypeError,
            OverflowError
        ):

            return self.reject(
                "MALFORMED_PREDICTION"
            )

        if error:

            return self.reject(error)

        probability = float(
            prediction[
                "probability_market_correction"
            ]
        )

        yes = self.evaluate_side(
            "YES",
            probability,
            float(prediction["yes_ask"])
        )

        no = self.evaluate_side(
            "NO",
            1 - probability,
            float(prediction["no_ask"])
        )

        eligible = [
            result
            for result in [yes, no]
            if result["approved"]
        ]

        if not eligible:

            return self.reject(
                "NO_QUALIFYING_SIDE",
                ticker=prediction["ticker"],
                yes_analysis=yes,
                no_analysis=no
            )

        # YES wins an exact edge tie, matching
        # the historical capital backtester.

        best = max(
            eligible,
            key=lambda item: item["net_edge"]
        )

        decision = self.parse_time(
            prediction["decision_time"]
        )

        end = self.parse_time(
            prediction["contract_end"]
        )

        execution_time = (
            decision
            + pd.Timedelta(minutes=1)
        )

        if execution_time >= end:

            return self.reject(
                "INSUFFICIENT_TIME_FOR_EXECUTION",
                ticker=prediction["ticker"],
                qualifying_signal=True
            )

        return {
            "approved": True,
            "action": "QUEUE_SIGNAL",
            "reason": "WAIT_FOR_NEXT_MINUTE",
            "signal_id": (
                f"{prediction['ticker']}:"
                f"{decision.isoformat()}"
            ),
            "ticker": prediction["ticker"],
            "contract_end": end.isoformat(),
            "signal_time": decision.isoformat(),
            "created_at": now.isoformat(),
            "execution_time": (
                execution_time.isoformat()
            ),
            "side": best["side"],
            "signal_probability": (
                best["probability"]
            ),
            "signal_price": best["price"],
            "signal_edge": best["net_edge"],
            "model": self.MODEL,
            "mode": "paper",
            "live_trading_enabled": False
        }

    # =========================================
    # 7. CAPITAL AND POSITION SIZING
    # =========================================

    def get_budget(
        self,
        balance,
        probability,
        price,
        sizing,
        daily_remaining
    ):

        total_remaining = max(
            0,
            balance - self.minimum_balance
        )

        budget = min(
            balance,
            self.max_trade,
            daily_remaining,
            total_remaining
        )

        if sizing == "adaptive":

            unit_cost = (
                price
                + self.calculate_fee(1, price)
            )

            if unit_cost >= 1:

                return 0.0

            kelly = max(
                0,
                (
                    probability - unit_cost
                ) / (1 - unit_cost)
            )

            adaptive_budget = balance * min(
                0.25 * kelly,
                0.05
            )

            budget = min(
                budget,
                adaptive_budget
            )

        return max(0.0, budget)

    def calculate_quantity(
        self,
        budget,
        price,
        sizing
    ):

        if not self.valid_price(price):

            return 0

        quantity = int(
            math.floor(budget / price)
        )

        if sizing == "single_contract":

            quantity = min(quantity, 1)

        while quantity > 0:

            fee = self.calculate_fee(
                quantity,
                price
            )

            cost = quantity * price + fee

            if cost <= budget + self.EPSILON:

                return quantity

            quantity -= 1

        return 0

    # =========================================
    # 8. CHECK ACCOUNT RISK LIMITS
    # =========================================

    def check_account(self, account):

        required = [
            "balance",
            "daily_pnl",
            "open_positions"
        ]

        if any(
            key not in account
            for key in required
        ):

            return self.reject(
                "INCOMPLETE_ACCOUNT_STATE"
            )

        try:

            balance = float(
                account["balance"]
            )

            daily_pnl = float(
                account["daily_pnl"]
            )

            open_positions = account[
                "open_positions"
            ]

            if not isinstance(
                open_positions, int
            ):

                return self.reject(
                    "INVALID_OPEN_POSITION_COUNT"
                )

        except (TypeError, ValueError):

            return self.reject(
                "INVALID_ACCOUNT_STATE"
            )

        if (
            not math.isfinite(balance)
            or not math.isfinite(daily_pnl)
            or balance < 0
            or open_positions < 0
        ):

            return self.reject(
                "INVALID_ACCOUNT_STATE"
            )

        if self.stop_at_target and (
            balance >= self.target_balance
        ):

            return self.reject(
                "TARGET_BALANCE_REACHED"
            )

        if balance <= (
            self.minimum_balance
            + self.EPSILON
        ):

            return self.reject(
                "MAXIMUM_TOTAL_LOSS_REACHED"
            )

        if open_positions >= (
            self.max_open_positions
        ):

            return self.reject(
                "OPEN_POSITION_LIMIT_REACHED"
            )

        daily_remaining = min(
            self.max_daily_loss,
            max(
                0,
                self.max_daily_loss + daily_pnl
            )
        )

        if daily_remaining <= self.EPSILON:

            return self.reject(
                "MAXIMUM_DAILY_LOSS_REACHED"
            )

        return {
            "approved": True,
            "balance": balance,
            "daily_remaining": daily_remaining,
            "total_remaining": max(
                0,
                balance - self.minimum_balance
            )
        }

    # =========================================
    # 9. DELAYED EXECUTION RECHECK
    # =========================================

    def evaluate_execution(
        self,
        signal,
        quote,
        account,
        strategy_id,
        now=None
    ):

        now = (
            self.utc_now()
            if now is None
            else self.parse_time(now)
        )

        if strategy_id not in self.STRATEGIES:

            return self.reject(
                "UNKNOWN_STRATEGY"
            )

        if (
            signal.get("approved") is not True
            or signal.get("action") != "QUEUE_SIGNAL"
            or signal.get("mode") != "paper"
            or signal.get(
                "live_trading_enabled"
            ) is not False
        ):

            return self.reject(
                "INVALID_SIGNAL"
            )

        if quote.get("ticker") != signal["ticker"]:

            return self.reject(
                "EXECUTION_TICKER_MISMATCH"
            )

        if quote.get("valid_quote") is not True:

            return self.reject(
                "INVALID_EXECUTION_QUOTE"
            )

        execution_time = self.parse_time(
            signal["execution_time"]
        )

        quote_time = self.parse_time(
            quote["timestamp"]
        )

        received_at = self.parse_time(
            quote["received_at"]
        )

        end = self.parse_time(
            signal["contract_end"]
        )

        if now < execution_time:

            return self.reject(
                "WAITING_FOR_EXECUTION_TIME"
            )

        if now >= end:

            return self.reject(
                "CONTRACT_EXPIRED"
            )

        if quote_time != execution_time:

            return self.reject(
                "EXECUTION_MINUTE_MISMATCH"
            )

        if not (
            quote_time <= received_at <= now
        ):

            return self.reject(
                "INVALID_QUOTE_RECEIPT_TIME"
            )

        if (
            now - quote_time
        ).total_seconds() > self.MAX_EXECUTION_AGE:

            return self.reject(
                "STALE_EXECUTION_QUOTE"
            )

        side = signal["side"]

        if side not in ["YES", "NO"]:

            return self.reject(
                "INVALID_SIGNAL_SIDE"
            )

        probability = float(
            signal["signal_probability"]
        )

        if not self.valid_probability(
            probability
        ):

            return self.reject(
                "INVALID_SIGNAL_PROBABILITY"
            )

        if probability < (
            self.MINIMUM_PROBABILITY
        ):

            return self.reject(
                "PROBABILITY_BELOW_THRESHOLD"
            )

        quote_price = quote[
            "yes_ask"
            if side == "YES"
            else "no_ask"
        ]

        if not self.valid_price(quote_price):

            return self.reject(
                "INVALID_EXECUTION_PRICE"
            )

        quote_price = float(quote_price)

        entry_price = round(
            quote_price + self.SLIPPAGE,
            8
        )

        if not self.valid_price(entry_price):

            return self.reject(
                "INVALID_PRICE_AFTER_SLIPPAGE"
            )

        unit_values = (
            self.calculate_expected_value(
                probability,
                entry_price
            )
        )

        if unit_values["net_edge"] < (
            self.MINIMUM_EDGE - self.EPSILON
        ):

            return self.reject(
                "EDGE_LOST_DURING_EXECUTION_DELAY",
                **unit_values
            )

        # Require known current-day realized P&L.
        # Phase 35 will provide this from SQLite.

        if account.get("pnl_date") != (
            now.date().isoformat()
        ):

            return self.reject(
                "ACCOUNT_DAILY_PNL_NOT_CURRENT"
            )

        # A conservative live-paper safeguard:
        # avoid entries crossing a UTC day boundary
        # until settlement-day accounting exists.

        if end.date() != now.date():

            return self.reject(
                "UTC_DAY_BOUNDARY_BLOCK"
            )

        risk = self.check_account(account)

        if not risk["approved"]:

            return risk

        sizing = self.STRATEGIES[
            strategy_id
        ]["sizing"]

        budget = self.get_budget(
            risk["balance"],
            probability,
            entry_price,
            sizing,
            risk["daily_remaining"]
        )

        quantity = self.calculate_quantity(
            budget,
            entry_price,
            sizing
        )

        if quantity < 1:

            return self.reject(
                "INSUFFICIENT_RISK_BUDGET",
                strategy=strategy_id,
                budget=budget,
                entry_price=entry_price
            )

        values = self.calculate_expected_value(
            probability,
            entry_price,
            quantity
        )

        if values["net_edge"] < (
            self.MINIMUM_EDGE - self.EPSILON
        ):

            return self.reject(
                "INSUFFICIENT_FINAL_NET_EDGE"
            )

        if values["cost"] > (
            budget + self.EPSILON
        ):

            return self.reject(
                "TRADE_COST_EXCEEDS_BUDGET"
            )

        worst_case_balance = (
            risk["balance"] - values["cost"]
        )

        if worst_case_balance < (
            self.minimum_balance - self.EPSILON
        ):

            return self.reject(
                "TOTAL_LOSS_LIMIT_VIOLATION"
            )

        return {
            "approved": True,
            "action": "PAPER_TRADE_CANDIDATE",
            "reason": "ALL_RISK_CHECKS_PASSED",
            "strategy": strategy_id,
            "sizing": sizing,
            "signal_id": signal["signal_id"],
            "ticker": signal["ticker"],
            "side": side,
            "signal_time": signal["signal_time"],
            "execution_time": (
                execution_time.isoformat()
            ),
            "evaluated_at": now.isoformat(),
            "contract_end": end.isoformat(),
            "signal_price": signal["signal_price"],
            "execution_quote": quote_price,
            "entry_price": entry_price,
            "slippage": self.SLIPPAGE,
            "budget": budget,
            "balance_before": risk["balance"],
            "worst_case_balance": (
                worst_case_balance
            ),
            **values,
            "mode": "paper",
            "live_trading_enabled": False,
            "order_placed": False
        }

    # =========================================
    # 10. DISPLAY RISK CONFIGURATION
    # =========================================

    def display_configuration(self):

        print("=" * 65)
        print("ETH KALSHI BOT - RISK ENGINE V4")
        print("=" * 65)

        print("Mode: PAPER / READ ONLY")
        print(f"Model: {self.MODEL}")

        print(
            f"Starting balance: "
            f"${self.starting_balance:.2f}"
        )

        print(
            f"Target balance: "
            f"${self.target_balance:.2f}"
        )

        print(
            f"Minimum balance: "
            f"${self.minimum_balance:.2f}"
        )

        print(
            f"Maximum trade cost: "
            f"${self.max_trade:.2f}"
        )

        print(
            f"Maximum daily loss: "
            f"${self.max_daily_loss:.2f}"
        )

        print(
            f"Minimum probability: "
            f"{self.MINIMUM_PROBABILITY:.2%}"
        )

        print(
            f"Minimum net edge: "
            f"${self.MINIMUM_EDGE:.2f}"
        )

        print(
            f"Estimated slippage: "
            f"${self.SLIPPAGE:.2f}"
        )

        print("Execution delay: 1 minute")
        print("Live trading enabled: False")

    # =========================================
    # 11. OFFLINE SAFETY TESTS
    # =========================================

    def self_test(self):

        self.display_configuration()

        print("\nRUNNING RISK ENGINE TESTS")
        print("=" * 65)

        results = []

        def check(name, condition):

            passed = bool(condition)

            results.append({
                "test": name,
                "passed": passed
            })

            print(
                f"{'PASS' if passed else 'FAIL'}"
                f" | {name}"
            )

        check(
            "Single-contract fee",
            self.calculate_fee(1, 0.50) == 0.02
        )

        check(
            "Multi-contract fee",
            self.calculate_fee(10, 0.50) == 0.18
        )

        check(
            "Fee-inclusive position sizing",
            self.calculate_quantity(
                1.00, 0.50, "fixed_budget"
            ) == 1
        )

        check(
            "Single-contract sizing limit",
            self.calculate_quantity(
                1.00, 0.20, "single_contract"
            ) == 1
        )

        check(
            "High confidence but negative edge",
            not self.evaluate_side(
                "NO", 0.9556, 0.97
            )["approved"]
        )

        check(
            "Positive edge below threshold",
            not self.evaluate_side(
                "NO", 0.4394, 0.37
            )["approved"]
        )

        check(
            "Qualifying expected value",
            self.evaluate_side(
                "YES", 0.75, 0.50
            )["approved"]
        )

        check(
            "Invalid price rejected",
            not self.evaluate_side(
                "YES", 0.75, 1.00
            )["approved"]
        )

        check(
            "NaN probability rejected",
            not self.evaluate_side(
                "YES", float("nan"), 0.50
            )["approved"]
        )

        now = pd.Timestamp(
            "2026-12-03T20:48:15Z"
        )

        prediction = {
            "ready": True,
            "prediction_parity_passed": True,
            "mode": "paper",
            "live_trading_enabled": False,
            "research_model": self.MODEL,
            "ticker": "KXETH15M-TEST",
            "decision_time": (
                "2026-12-03T20:48:00Z"
            ),
            "timestamp": (
                "2026-12-03T20:48:13Z"
            ),
            "contract_start": (
                "2026-12-03T20:45:00Z"
            ),
            "contract_end": (
                "2026-12-03T21:00:00Z"
            ),
            "probability_market_correction": 0.75,
            "yes_ask": 0.50,
            "no_ask": 0.51
        }

        signal = self.create_signal(
            prediction,
            now
        )

        check(
            "Qualifying signal generated",
            signal["approved"]
            and signal["side"] == "YES"
        )

        check(
            "One-minute execution delay",
            signal.get("execution_time")
            == "2026-12-03T20:49:00+00:00"
        )

        check(
            "Stale prediction rejected",
            not self.create_signal(
                prediction,
                now + pd.Timedelta(minutes=1)
            )["approved"]
        )

        unsafe_prediction = {
            **prediction,
            "live_trading_enabled": True
        }

        check(
            "Real-money mode rejected",
            not self.create_signal(
                unsafe_prediction,
                now
            )["approved"]
        )

        account = {
            "balance": self.starting_balance,
            "daily_pnl": 0.0,
            "open_positions": 0,
            "pnl_date": "2026-12-03"
        }

        quote = {
            "ticker": prediction["ticker"],
            "timestamp": (
                "2026-12-03T20:49:00Z"
            ),
            "received_at": (
                "2026-12-03T20:49:12Z"
            ),
            "yes_ask": 0.49,
            "no_ask": 0.52,
            "valid_quote": True
        }

        execution_now = pd.Timestamp(
            "2026-12-03T20:49:15Z"
        )

        early = self.evaluate_execution(
            signal,
            quote,
            account,
            "B2",
            now
        )

        check(
            "Early execution blocked",
            early["reason"]
            == "WAITING_FOR_EXECUTION_TIME"
        )

        print("\nSIMULATED STRATEGY COMPARISON")
        print("-" * 65)

        candidates = []

        for strategy_id in self.STRATEGIES:

            result = self.evaluate_execution(
                signal,
                quote,
                account,
                strategy_id,
                execution_now
            )

            candidates.append(result)

            check(
                f"{strategy_id} valid candidate",
                result["approved"]
            )

            if result["approved"]:

                print(
                    f"     Quantity: "
                    f"{result['quantity']} | "
                    f"Cost: "
                    f"${result['cost']:.2f} | "
                    f"Fee: "
                    f"${result['fee']:.2f} | "
                    f"Expected profit: "
                    f"${result['expected_profit']:.4f}"
                )

        expensive_quote = {
            **quote,
            "yes_ask": 0.70,
            "no_ask": 0.31
        }

        check(
            "Edge deterioration rejected",
            not self.evaluate_execution(
                signal,
                expensive_quote,
                account,
                "B2",
                execution_now
            )["approved"]
        )

        daily_loss_account = {
            **account,
            "daily_pnl": -self.max_daily_loss
        }

        check(
            "Daily loss limit enforced",
            not self.evaluate_execution(
                signal,
                quote,
                daily_loss_account,
                "B2",
                execution_now
            )["approved"]
        )

        total_loss_account = {
            **account,
            "balance": self.minimum_balance
        }

        check(
            "Total loss limit enforced",
            not self.evaluate_execution(
                signal,
                quote,
                total_loss_account,
                "B2",
                execution_now
            )["approved"]
        )

        occupied_account = {
            **account,
            "open_positions": 1
        }

        check(
            "Open position limit enforced",
            not self.evaluate_execution(
                signal,
                quote,
                occupied_account,
                "B2",
                execution_now
            )["approved"]
        )

        target_account = {
            **account,
            "balance": self.target_balance
        }

        check(
            "Target balance stop enforced",
            not self.evaluate_execution(
                signal,
                quote,
                target_account,
                "B2",
                execution_now
            )["approved"]
        )

        near_floor_account = {
            **account,
            "balance": (
                self.minimum_balance + 0.10
            )
        }

        check(
            "Near-floor capital protected",
            not self.evaluate_execution(
                signal,
                quote,
                near_floor_account,
                "B2",
                execution_now
            )["approved"]
        )

        check(
            "Expired contract rejected",
            not self.evaluate_execution(
                signal,
                quote,
                account,
                "B2",
                pd.Timestamp(
                    "2026-12-03T21:00:01Z"
                )
            )["approved"]
        )

        check(
            "Wrong execution minute rejected",
            not self.evaluate_execution(
                signal,
                {
                    **quote,
                    "timestamp": (
                        "2026-12-03T20:48:00Z"
                    )
                },
                account,
                "B2",
                execution_now
            )["approved"]
        )

        check(
            "Stale account P&L rejected",
            not self.evaluate_execution(
                signal,
                quote,
                {
                    **account,
                    "pnl_date": "2026-12-02"
                },
                "B2",
                execution_now
            )["approved"]
        )

        check(
            "No actual orders placed",
            all(
                result.get("order_placed") is False
                for result in candidates
                if result["approved"]
            )
        )

        passed = sum(
            result["passed"]
            for result in results
        )

        failed = len(results) - passed

        report = {
            "timestamp": (
                self.utc_now().isoformat()
            ),
            "tests": len(results),
            "passed": passed,
            "failed": failed,
            "results": results,
            "sample_signal": signal,
            "sample_candidates": candidates,
            "live_trading_enabled": False
        }

        self.atomic_json(
            self.directory
            / "risk_engine_tests.json",
            report
        )

        print("\nRISK ENGINE TEST SUMMARY")
        print("=" * 65)

        print(f"Total tests: {len(results)}")
        print(f"Passed: {passed}")
        print(f"Failed: {failed}")

        print(
            f"Risk engine ready: "
            f"{failed == 0}"
        )

        print("Trade execution: DISABLED")
        print("Live trading enabled: False")

        if failed:

            raise RuntimeError(
                "Risk engine validation failed."
            )

        return report


if __name__ == "__main__":

    engine = RiskEngine()

    engine.self_test()
