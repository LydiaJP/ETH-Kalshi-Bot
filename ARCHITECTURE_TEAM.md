# Phase 0 · ETH baseline and upgrade plan

Inspected a clean main checkout at 880b4a1 from https://github.com/LydiaJP/ETH-Kalshi-Bot.git. The Windows worktree, its branch and unpublished changes are unknown. Git excludes data, models, keys, logs and environment files. Preserve those in place. Never copy credentials to GitHub. No production account or model validation was possible.

## Existing system

* dashboard/app.py runs the Streamlit terminal with ten views including personal account, execution and model analytics. Root dashboard.py is empty. Preserve the terminal and its CSV, JSON and database readers. Dashboard requirements omit ML and signing dependencies included at root.
* src/bot.py and config.yaml describe the original ETH paper workflow. Active V4 components live in separate modules. Historical collection, Kalshi archives and feature_engineering_v4 feed train_model_v4. LiveFeatureEngineering combines completed ETH candles and contract observations. LivePredictionEngine checks model feature order, calibration and holdout parity and writes data/live/predictions/latest_prediction.json. Preserve models/best_model_v4.joblib and data/feature_columns_v4.csv. Selected and research probabilities differ. Reported ETH accuracy 78.49% is an unverified historical reference only.
* KalshiClient discovers ETH contracts. StreamCoordinator handles rollover and order books. KalshiAuth requires disabled live trading and Ed25519 keys. KalshiAccount restricts GET endpoints and AccountSync publishes snapshots. Verify signing compatibility and balance field semantics before relying on production data. Paginated results may be incomplete.
* RiskEngine validates signals, fees, sizing and delayed execution. PaperExecution, TradingDatabase and shadow reconciliation track experiments. All 16 offline shadow and cycle tests passed. Empty risk_manager, prediction_engine and trade_executor modules are unsuitable integration points.
* Single series identifiers, shared latest files and ETH schemas make parallel reuse unsafe. Keep experimental accounting isolated. Never run independent executors against a shared budget.

## Estimated sequence

1. Isolate discovery, storage and dashboards by asset and verify clocks and failure states (2–4 days).
2. Collect BTC history, validate asset-specific labels and walk-forward calibration, reproduce ETH parity locally (1–3 weeks plus data collection).
3. Integrate portfolio simulation, event studies and reconciliation (1–2 weeks). Compare after fees with existing shadow results over multiple regimes.
4. Require independent model review, out-of-sample and forward paper evidence. Live order management requires separate authorization and exchange integration testing. No live rollout scheduled.
