# ETH Kalshi Bot · BTC and ETH paper team

This branch adds a local paper worker and a Streamlit dashboard. **Paper mode is the only execution mode in src.team.** It has no live order route. No credentials are needed for the steps below. Keep .env, private keys, models and account snapshots out of Git. Run one worker and keep the dashboard private.

## VS Code setup on Windows

Open PowerShell in VS Code. First check the existing checkout.

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
git status --short --branch
git fetch origin
git switch team/paper-command-center
git branch --show-current
```

If Git reports local changes, preserve them before switching. If any command fails, stop and resolve it. Continue only when the printed branch is team/paper-command-center. The fast-forward below does not merge into main. Use 64-bit Python 3.12 with the Windows Python launcher.

```powershell
git pull --ff-only origin team/paper-command-center
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -v
```

Skip venv creation if the project already has a compatible .venv. No new dependencies are needed beyond the root requirements. The smaller dashboard requirements omit some research dependencies. No activation script or execution policy change is needed.

## Check the local ETH V4 model

Stop the team worker and any standalone ETH prediction or feature process first. They share live buffer and prediction files. Only load your own trusted joblib and pickle files. The following check reads the model and historical data, writes parity reports and live cache files, and attempts a current observation without opening the paper ledger or routing orders.

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m src.team --diagnose-eth
$LASTEXITCODE
```

Required local files are models/best_model_v4.joblib, data/feature_columns_v4.csv, data/training_dataset_v4.pkl and data/holdout_predictions_v4.csv. V4 training places 487 ETH inputs first. If data/feature_columns_v3.csv exists it must agree with this prefix. The loader checks the bundle, feature order and historical parity across six outputs. Historical data only serves parity checks. Nothing retrains or overwrites your weights or training files.

Expect Prediction parity passed: True followed by V4 live alignment passed, the ticker, UTC minute, selected model and UP probability. Exit 0 also requires no missing inputs. Exit 1 can indicate a model failure or temporary data unavailability. Check the printed reason. On a cold start the engine may spend several minutes downloading 30 days of Coinbase candles. A new contract needs a completed minute plus a ten-second publication delay. Some rolling market inputs need more observations. Retry mid-contract after warm-up. For schema or parity failures, check the original training environment and matching file versions before proceeding.

## Terminal 1 · start paper mode

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m src.team
```

Wait for PAPER ONLY and a decision for each asset. The default simulated budget is $15. It is separate from your exchange account. Settings are in team.json. With ETH enabled, the worker starts one background V4 producer and polls for each newly completed minute. It uses only fresh in-memory V4 outputs matching the active Kalshi ticker and window. It never imports ETH signals from a saved forecast or holdout file. Do not start a second producer. BTC still uses its own file. For one paper cycle instead of continuous operation use ` .\.venv\Scripts\python.exe -m src.team --once`. This can record simulated fills.

## Terminal 2 · dashboard

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m streamlit run .\team_app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501 in a browser. The legacy ETH terminal remains in dashboard/app.py.

## Terminal 3 · verify

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
(Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8501/_stcore/health').Content
.\.venv\Scripts\python.exe -m src.team --status
$LASTEXITCODE
```

Expect ok for the web server. Status returns 0 when both assets have journal entries aged 0–30 seconds, 1 when missing or stale. Repeat after another cycle and check timestamps advance. Fresh records alone do not establish healthy feeds. Check the tickers, book sync indicators, warnings and decision reasons. A halted team still monitors markets. BTC can report No matching model output until its producer exists. ETH shows the selected UP probability or a specific diagnostic. A displayed prediction can still be vetoed for missing inputs, price, exposure or other risk checks. Missing or stale candles block proposals. A feed warning means reduced news coverage. A disconnected account is expected without separate authenticated sync.

## Safe shutdown

In terminal 3 run

```powershell
.\.venv\Scripts\python.exe -m src.team --halt
.\.venv\Scripts\python.exe -m src.team --status
```

Confirm HALTED, then press **Ctrl+C** in terminal 1 and terminal 2 separately. The dashboard Emergency stop also blocks new team fills. The halt persists in data/team/team.db across restarts. It does not close positions or control legacy workers. Reopen both programs and use **Resume paper** only when ready. Existing simulated positions are checked for settlement when the worker runs.

## Readiness and limits

* ETH needs the original trusted V4 model, feature schema, training data and holdout predictions and the integrated prediction service. The reported 78.49% historical benchmark has not been reproduced in this checkout. BTC requires its own validated forecast producer. No trained BTC model ships here.
* Nine role views share deterministic calculations. They are not autonomous model instances. RSS coverage, sentiment, duplicate detection and regime rules are provisional. The lab requires at least 150 eligible settled observations per asset and never promotes models.
* Paper fills use top-of-book depth, assumed slippage and estimated fees. No partial fills, exchange routing or whole-account P&L reconciliation. Account display uses the existing read-only snapshot when available. Reserved capital is unavailable.
* Linux Python 3.12 checks covered the test suite, public market reads, worker startup, Streamlit health, page loading and paper controls. Windows PowerShell, private account access and trained model performance remain unverified.

See [architecture](ARCHITECTURE_TEAM.md) and [operating assumptions](TEAM_RUNBOOK.md).
