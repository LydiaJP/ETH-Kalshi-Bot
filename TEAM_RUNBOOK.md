# Running the paper team locally

Review ARCHITECTURE_TEAM.md first. Use a separate checkout if your Windows tree has unpublished changes. Keep private files local. The original dashboard and worker commands are unchanged.

From the repository root in the existing Python environment, install requirements.txt if needed. Use separate terminals for the following commands.

```powershell
python -m src.team
python -m streamlit run team_app.py --server.address 127.0.0.1
```

Open the local Streamlit URL. Keep it private. Anyone with access can see account data and operate the team stop. Stop the worker with Ctrl+C. The dashboard stop persists in data/team/team.db and blocks new team entries while monitoring and settlement continue. It cannot stop separate ETH processes. Run one worker. Do not run other execution engines against this budget.

ETH V4 starts automatically inside src.team. Do not run the standalone prediction engine concurrently. Run python -m src.team --diagnose-eth with the worker stopped for local parity and live checks. See README.md for expected output and warm-up details.

Optional read-only service with the original private account environment restored

```powershell
python -m src.account_sync
```

Account sync requires existing credentials and KALSHI_LIVE_TRADING_ENABLED=false. Never paste a private key into chat. The dashboard hides stale snapshots. Equity adds reported cash and portfolio position value. Exposure uses complete market positions only. Resting-order reserves are unavailable. Performance covers only this paper ledger. No live order route exists.

## Operating assumptions

* Use the Settings page. Confirmed database settings override team.json. Limits are USD, prices and edges are dollars per one-dollar payout, ages use seconds. Defaults are experimental. Fees approximate a taker schedule rounded up to cents. Spread is embedded in the ask. Entry size is capped by visible top depth. Paper stops may fill partially and remain pending. Network delays can exceed the price target. See the README for the ledger migration, risk limits and cash-flow accounting.
* Discovery checks active binary contracts in configured 15-minute series. Verify series rules before changing identifiers. Countdown ends at close. A missing next opening means none was returned. Settlement requires a finalized YES/NO result. Voids need manual review. Spot charts use Coinbase completed minute bars, which can differ from Kalshi settlement indices.
* The ETH adapter reads the selected V4 prediction. It does not reproduce legacy delayed execution. BTC requires an independently validated producer writing the same schema with asset BTC and matching ticker. No BTC weights ship here. Missing forecasts cause NO TRADE. The lab studies each asset independently after 150 settled observations. It uses expanding windows and labels known before each fold. It never deploys a model. Require historical and forward paper validation before enabling any new producer.
* News is best effort. Feed titles and normalized title matches approximate sentiment, commentary and duplicates. Related reporting may survive. Reaction windows use completed minute closes and can include the publication minute. Historical means are descriptive, subject to sample size and incomplete coverage. First-seen times are stored. No causal inference or guaranteed breaking-news coverage.
* Team roles are deterministic functions and views. Journal entries include skipped decisions. Outcome and trade rows join by ticker. Times are UTC epoch seconds. Paper P&L uses settlement observation time and current open marks. Reporting uses Eastern time. Missing marks mean unknown net. Calibration uses first forecasts and can mix model versions. The research view does not reproduce a portfolio backtest.
* Keep data/team private and monitor disk usage. History accumulates while the worker is running. There is no automatic pruning or service installation.

## Offline checks

```powershell
python -m unittest src.test_shadow_cycle src.test_shadow_execution src.test_team
```
