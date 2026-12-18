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

## Terminal 1 · start paper mode

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m src.team
```

Wait for PAPER ONLY and a decision for each asset. The default simulated budget is $15. It is separate from your exchange account. Settings are in team.json. The worker reads forecasts and performs monitoring, recording and simulated settlement. It does not train or launch a prediction model. For one paper cycle instead of continuous operation use ` .\.venv\Scripts\python.exe -m src.team --once`. This can record simulated fills.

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

Expect ok for the web server. Status returns 0 when both assets have journal entries aged 0–30 seconds, 1 when missing or stale. Repeat after another cycle and check timestamps advance. Fresh records alone do not establish healthy feeds. Check the tickers, book sync indicators, warnings and decision reasons. A halted team still monitors markets. No matching model output is expected without validated forecast files. Missing or stale candles block proposals. A feed warning means reduced news coverage. A disconnected account is expected without separate authenticated sync.

## Safe shutdown

In terminal 3 run

```powershell
.\.venv\Scripts\python.exe -m src.team --halt
.\.venv\Scripts\python.exe -m src.team --status
```

Confirm HALTED, then press **Ctrl+C** in terminal 1 and terminal 2 separately. The dashboard Emergency stop also blocks new team fills. The halt persists in data/team/team.db across restarts. It does not close positions or control legacy workers. Reopen both programs and use **Resume paper** only when ready. Existing simulated positions are checked for settlement when the worker runs.

## Readiness and limits

* ETH needs the original trusted V4 model, feature schema, training data and holdout predictions plus the existing prediction service. The reported 78.49% historical benchmark has not been reproduced in this checkout. BTC requires its own validated forecast producer. No trained BTC model ships here.
* Nine role views share deterministic calculations. They are not autonomous model instances. RSS coverage, sentiment, duplicate detection and regime rules are provisional. The lab requires at least 150 eligible settled observations per asset and never promotes models.
* Paper fills use top-of-book depth, assumed slippage and estimated fees. No partial fills, exchange routing or whole-account P&L reconciliation. Account display uses the existing read-only snapshot when available. Reserved capital is unavailable.
* Linux Python 3.12 checks covered the test suite, public market reads, worker startup, Streamlit health, page loading and paper controls. Windows PowerShell, private account access and trained model performance remain unverified.

See [architecture](ARCHITECTURE_TEAM.md) and [operating assumptions](TEAM_RUNBOOK.md).
