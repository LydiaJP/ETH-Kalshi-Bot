# ETH Kalshi Bot

A Windows-first ETH 15-minute trading terminal. The V4 prediction engine produces technical probabilities for the existing Paper simulator and the Kalshi Demo worker. Demo uses a separate account, authenticated exchange state and a Demo-only transport. Production orders and transfers are locked.

## Windows installation

Run these commands in Windows PowerShell. Python 3.12 and Git must already be installed.

```powershell
git clone https://github.com/LydiaJP/ETH-Kalshi-Bot.git
Set-Location .\ETH-Kalshi-Bot
git switch --track origin/codex/paper-runtime-repair
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m pytest -q tests src
.\.venv\Scripts\python.exe -m src.app_preflight
```

For an existing checkout, fetch the branch, switch to it and use `git pull --ff-only` before reinstalling dependencies. Keep your existing `.env`, keys, `models/` and `data/`. If Windows blocks script execution, invoke the supervisor with `powershell -NoProfile -ExecutionPolicy Bypass -File .\manage_ai.ps1 -Action start` for that launch.

The local V4 bundle and parity inputs are `models/best_model_v4.joblib`, `data/feature_columns_v3.csv`, `data/feature_columns_v4.csv`, `data/training_dataset_v4.pkl` and `data/holdout_predictions_v4.csv`. Use your existing assets in those locations. Restore your trusted existing `data/ETH_1m.csv` or `data/live/candles/ETH_1m_buffer.pkl` as the ETH warm-up seed. The worker repairs missing bars incrementally and holds entries until the window is complete. The preflight reports missing assets and keeps Paper accounting, the dashboard and public research available while inference is blocked.

## Launch and operate

```powershell
.\manage_ai.ps1 -Action start
```

Open **http://localhost:8501**. In another PowerShell window in the project directory, use `.\manage_ai.ps1 -Action status`, `.\manage_ai.ps1 -Action stop` or `.\manage_ai.ps1 -Action restart`. Deliberate supervisor shutdown persists Pause. A supervised worker crash recovers journaled orders before considering further submissions.

1. Open **Trading Control** and enter your local control password. Select **Paper** or **Demo** and click **Apply mode**. Switching modes pauses new entries.
2. Click **Start / Resume**. **Pause** blocks new entries and leaves managed Demo stop-loss monitoring in place. **Emergency Stop** blocks further submissions in both modes. An already accepted order can still fill. The worker cancels a resting order only when it can verify the order belongs to this bot. It keeps reconciling and reports open positions.
3. Type **RESET EMERGENCY** to clear the latch. The system remains paused until the next Start. The risk settings allow a smaller allocation or a higher minimum edge. Saving them pauses new entries.
4. Review **Learning & News** for model progress, shadow predictions, feed health, economic releases, headlines and reaction data. A fresh release or high-impact headline can temporarily suspend new Demo entries. `ETH_BOT_NEWS_PAUSE=0` disables that entry-only filter.

### Paper readiness

```powershell
.\.venv\Scripts\python.exe -m src.bot --validate-only
.\.venv\Scripts\python.exe -m src.production_readiness
```

Run model validation with the supervisor stopped. After startup, verify **Trading Control → Paper** and a fresh V4 prediction before starting Paper entries. Paper uses the reconciled ledger in `data/live/paper/ledger.db`. Older Paper strategy balances remain separate, and the coordinator continues settling old Paper positions before opening a new position. The Demo orders and accounting files remain in their existing location. Set defaults under `paper_trading` in `config.yaml`. In Trading Control → Paper → Paper settings and balance, the authenticated operator can override the risk settings and milestone. Saving settings pauses entries and the worker loads them on its next cycle. To change simulated cash, pause Paper and wait for any open position to close or settle, then enter the new available balance. The adjustment is logged as funding and preserves P&L and loss limits. The starting-balance setting applies when a Paper ledger is created. UTC determines the daily loss boundary.

### Demo activation

- Leave `KALSHI_DEMO_AUTOMATION=0` while testing. Configure the Demo key ID and key path in the local `.env` using a Demo credential distinct from any production credential. Use a dedicated primary Demo account with no unrelated positions, orders or concurrent manual traders on shard 2.
- Start paused and check that the worker reports a verified fresh Demo snapshot and the correct positions. Keep automatic submissions disabled while validating the local model inputs and API compatibility. The local read-only authentication check is `.\.venv\Scripts\python.exe -m src.demo_client`.
- After your offline safety tests and read-only checks pass, set `KALSHI_DEMO_AUTOMATION=1` locally, restart with `.\manage_ai.ps1 -Action restart -Demo`, select **Demo** and click **Start / Resume**. Begin with a smaller allocation in **Demo risk settings** if you want a supervised rollout. No balance milestone forces entries.
- If the worker reports `UNRESOLVED_ORDER`, it will keep checking official orders and fills. An absent order after a network interruption does not prove the request failed. Keep the journal, check the Demo account and client order ID, and resolve the discrepancy before continuing. Missing signed evidence keeps the worker blocked.
- The stop triggers at a 50% estimated loss of all-in cost. A forward-validated strategy can exit earlier. Protective orders use the executable side of the Demo book, are reduce-only and never deliberately rest. Liquidity and exchange delays can leave a position open until settlement.

## Architecture and runtime state

| Service | Role |
| --- | --- |
| Main AI | Reads public ETH and Kalshi data, validates V4 inference, and runs the fractional Paper account. |
| Learning and News | Uses public market data to evaluate shadow challengers and monitor news and calendars. |
| Demo Worker (optional) | Start with `-Demo` to sync Demo capital, positions, orders and fills. |
| Dashboard | Shares control state and presents monitoring and reporting. The browser does not host the worker. |

`-ProductionReadOnly` adds the existing read-only production WebSocket and account display. `-Research` additionally starts archived research workers when you intentionally want those views. Their simulated results are separate from Demo.

`data/demo_execution/` holds the control database, pre-submit journal, official settlements, funding ledger and reports. The control DB adds application-mode and Demo-risk tables in place. Automatic submission requires a new authenticated start action, so an old validation-only Start cannot arm this release. The cumulative loss limit uses realized losing slices before profit offsets. UTC is the daily boundary. Entries reserve full worst-case cost regardless of the protective trigger. Demo cash changes are attributed to reconciled trades or verified shard/subaccount transfers. Other unexplained changes block trading.

Learning fits a regularized ensemble and calibration layer around V4. It freezes challengers before an independent forward window and compares calibration and economics using displayed depth, spread, conservative slippage and fees. News features use original publication and first-seen times. Promotions and rollback require multi-day evidence. Simulation evidence does not establish future profitability. See [requirements](docs/REQUIREMENTS.md) and [validation status](docs/PROGRESS.md).

The default dashboard is loopback-only. A future remote host must run the worker independently, share its persistent state with Streamlit, enforce TLS and restrict viewers. This branch supports optional Streamlit OIDC with an authorized identity allowlist and password-protected control actions. Configure provider secrets locally. No remote service is deployed by this project.

See [the Paper repair report and production checklist](docs/PAPER_RUNTIME.md).
