# ETH Kalshi Bot · BTC and ETH paper team

This branch adds a local paper worker and a Streamlit dashboard. **Paper mode is the only execution mode in src.team.** It has no live order route. No credentials are needed for the steps below. Keep .env, private keys, models and account snapshots out of Git. Run one worker and keep the dashboard private.


## Concurrent paper trading

[Cloud deployment and backup guide](CLOUD.md) · [Paper comparisons](#paired-execution-check)

The worker evaluates both markets each cycle. It ranks proposals by estimated net edge divided by entry price plus fee and spread. It reserves a share of remaining capacity for competing proposals when possible. Inside one SQLite write transaction each fill updates available cash, marked equity, fees, loss capacity and exposure before the next decision. Trades are unique by ticker. An opposite position in the same asset is blocked. Orders use visible top depth on both sides. Unfilled entry quantity is discarded. Exits run independently of entry approval.

New accounts use 4 total positions, 2 per asset, 35% of marked equity combined and 20% per asset. An additional 20% combined ceiling applies when recent or full sample return correlation adjusted for trade direction reaches 0.70 or either estimate is missing. Entry basis includes fees. These are entry caps, so later equity declines can increase exposure percentages. Missing executable marks block new entries. Thin books and gaps can prevent a stop or worsen its price.

Existing accounts keep their cash, trades, history and saved ceilings. In Settings check open positions, percentages and both confidence fields. Old saved floors below the new default are raised to 75% in memory. To adopt the percentage-only profile set open positions to 4 and per asset to 2, set 35 / 20 / 20, uncheck the additional USD ceiling, and explicitly SAVE. Leave archive/reset unchecked. Existing stops retain their original terms.

One independent validated forecast per asset can enter per cycle. Overlapping ETH tickers prioritize untraded windows. BTC requires an aligned independent forecast. Normal 15-minute markets often have only one active ticker per asset. Four slots require four distinct opportunities. The 75% screen uses the selected direction probability. Raw Market is a benchmark, and its calibration and profitability are unproven. Model selection and private weights are unchanged.

### Paired execution check

Run `python -m src.paper_compare` from the repository root. Both arms use separate temporary $50 ledgers with identical synthetic 12-window signals, spreads, fee rounding, slippage, depth, partial stops, settlement and daily order limits. Outcomes are applied after entries. This tests allocation, not forecast quality. No actual holdout returns are inferred.

| Metric | One slot | Four slots |
|---|---:|---:|
| Net including fees | +$1.61 | −$2.28 |
| Fees | $0.61 | $0.56 |
| Trades / skipped signals | 12 / 12 | 12 / 12 |
| Win rate | 75% | 58.33% |
| Maximum observed drawdown | 7.32% | 7.16% |
| Profit factor | 1.28 | 0.66 |
| Mean net return on entry cost | 19.91% | −3.59% |
| Mean exposure after entry decisions | 3.37% | 2.73% |
| Windows with both assets losing | 0 | 1 |
| Mean window return / standard deviation | 0.110 | −0.179 |

The multi-position arm used up its daily entries earlier. The ratio is unannualized and drawdown only reflects observed marks. The synthetic inputs were chosen to exercise risks. Collect forward evidence before drawing strategy conclusions.

## Shared paper portfolio · Windows update

Stop prior versions first. Keep the old data directory, credentials and model files in place. Close every worker and Streamlit process that uses this checkout. For an optional external backup, copy the complete data/team folder after stopping all processes. Do not run an older worker against the upgraded ledger.

In VS Code PowerShell, verify the working tree and preserve any unpublished edits before switching. Run these commands in sequence and stop on errors. If a compatible .venv already exists, the conditional skips creation. No activation script is required.

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
git status --short --branch
git fetch origin
git switch team/paper-command-center
git pull --ff-only origin team/paper-command-center
git log -4 --oneline
if (!(Test-Path .\.venv\Scripts\python.exe)) { py -3.12 -m venv .venv }
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m pip install -r .\requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m src.team
```

Leave this worker running. In terminal 2 open the private dashboard and visit http://127.0.0.1:8501.

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m streamlit run team_app.py --server.address 127.0.0.1 --server.port 8501
```

In terminal 3 inspect the actual paper ledger and decisions. Initial warm-up can take several minutes. The report prints initial cash, available cash, equity, sizing budget, exposure and fees in dollars. A nonzero exit status can mean the journal is stale. Review the individual reasons as well.

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
.\.venv\Scripts\python.exe -m src.team --status
(Invoke-WebRequest -UseBasicParsing 'http://127.0.0.1:8501/_stcore/health').Content
```

For an end-to-end paper check run this from terminal 3 while the continuous worker runs.

```powershell
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m src.paper_check
$LASTEXITCODE
```

The command runs simulated V4, order, stop and accounting tests with temporary databases, then opens the existing ledger read-only. It reports any field the previous validator would have rejected, its type and source. Saved dashboard settings override team.json. Numeric settings are normalized in memory. Invalid limits still block both assets. A $50 account targets $5 at 10% sizing before exposure and loss limits including entry fees. Daily, total and drawdown loss budgets can reduce size further.

Exit 0 means the isolated tests passed and there is recent worker and stop scan evidence plus complete V4 observations across three consecutive ETH contracts including the current one. Exit 2 means more ETH evidence is needed. Retry several minutes into the third contract or later. Exit 1 indicates a failed check, halt, missing marks or stale worker. Check individual decisions. Insufficient edge can be normal. BTC needs independent model output. This check does not require a fill, confirm BTC readiness or guarantee a stop price.

To block new entries, run the following in terminal 3. Check HALTED and inspect open positions. While the worker runs, stops and settlement continue. Wait for positions to close or request a paper exit before shutdown. Ctrl+C in each process stops it. No stops can execute while the worker is offline. Resume paper clears the persisted halt.

```powershell
.\.venv\Scripts\python.exe -m src.team --halt
.\.venv\Scripts\python.exe -m src.team --status
```

### Accounting and controls

* On first database initialization the existing team trades table becomes archived_trades_0 in the same SQLite transaction. Its open trades are frozen in the archive. The full journal, outcomes, news, candles and legacy ETH databases remain intact. Settings provides archive access. Never delete the database to restart.
* One $50 account serves BTC and ETH. Available cash is initial cash plus signed cash changes and gross exit proceeds minus entry principal and all actual simulated fees. There are no pending entry reservations. Equity adds remaining contracts at the last complete fresh top bid. An unknown mark hides equity and blocks new positions. Marks exclude future exit fees. The chart tracks changes at observed marks, so an intrapoll peak or drawdown can be missed.
* Budget is 10% of available cash rounded down to cents. With compounding off the sizing base is original starting cash, capped at available cash. The $5 starting budget is a ceiling. The combined percentage cap, full-loss budgets and depth can reduce it further. Entries round up to cents after slippage, exits down. Fees round up per fill. The existing one-unit signal screen is followed by whole-contract sizing inside a serialized transaction.
* Defaults include four concurrent positions, $3 Eastern daily loss, $5 cumulative loss, 10% cash-flow-adjusted peak drawdown, three consecutive losses and 12 entries per Eastern day. Full remaining cost counts against loss capacity. Defaults also include a 4-cent maximum spread, 1-cent slippage, 0.07 fee coefficient, 60-second closing buffer, 20-second quote age and 90-second prediction age. ETH minimum probability and edge are 75% and 5 cents. BTC uses 75% and 7 cents. Stale or missing model data cannot authorize an entry.
* The independent worker loop checks held-side executable bids, then waits two seconds between scans. API timeouts and sequential requests can delay scans. It targets 50% loss of original entry principal before fees. A crossed target latches the exit for the remaining quantity. A new partial fill requires fresh bid capacity. Unchanged top depth at the same price is not reused. Thin books, gaps, rejected requests, slippage and fees can produce larger losses. Only the top level is simulated. At expiration the worker waits for a finalized YES or NO. There is no real order endpoint.
* Settings changes require typing SAVE. The saved stop applies to new entries. To change initial cash or reset, be flat, select archive and type RESET. This archives the active trades, starts a new account and halts entries. Previous flows, equity points and exits remain keyed to the old account. No history deletion control exists. Deposits, withdrawals and signed adjustments require confirmation and a flat portfolio. Cash changes are excluded from trading P&L.
* Performance uses America/New_York and Monday weeks. Net is change in cash-flow-adjusted equity, using the last observed mark before the period. Unrealized change equals net less realized exit gains. Returns are simple contributions against opening shared equity, without cash-flow timing weights. Partial exits allocate entry costs to realized results. A mixed close shows its final reason and the underlying fills. Research describes observed results and has no permission to change risk settings.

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

Required local files are models/best_model_v4.joblib, data/feature_columns_v4.csv, data/training_dataset_v4.pkl and data/holdout_predictions_v4.csv. V4 training places 487 ETH inputs first. If data/feature_columns_v3.csv exists it must agree with this prefix. The loader checks the bundle, feature order and historical parity across six outputs. In the prediction service, historical data only serves parity checks. Nothing retrains or overwrites your weights or training files.

Expect Prediction parity passed: True followed by V4 live alignment passed, the ticker, UTC minute, selected model and UP probability. Exit 0 also requires no missing inputs. Exit 1 can indicate a model failure or temporary data unavailability. Check the printed reason. On a cold start the engine may spend several minutes downloading 30 days of Coinbase candles. A new contract needs a completed minute plus a ten-second publication delay. Some rolling market inputs need more observations. Retry mid-contract after warm-up. For schema or parity failures, check the original training environment and matching file versions before proceeding.

## Terminal 1 · start paper mode

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m src.team
```

Wait for PAPER ONLY and a decision for each asset. The shared paper account starts at $50 and is separate from exchange funds. Settings saved through the dashboard override team.json. With ETH enabled, the worker starts one background V4 producer and polls for each newly completed minute. It uses only fresh in-memory V4 outputs matching the active Kalshi ticker and window. It never imports ETH signals from a saved forecast or holdout file. Do not start a second producer. BTC uses its own local minute model once trained, otherwise the legacy BTC file. For one paper cycle instead of continuous operation use ` .\.venv\Scripts\python.exe -m src.team --once`. This can record simulated fills. Continuous stops require the full worker.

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

Confirm HALTED, then press **Ctrl+C** in terminal 1 and terminal 2 separately. The dashboard Emergency stop also blocks new entries. Open positions still need the worker for stops and settlement. Keep it running until flat if you need that protection. The halt persists in data/team/team.db across restarts. It does not close positions or control legacy workers. Reopen both programs and use **Resume paper** only when ready. Existing simulated positions are checked for settlement when the worker runs.

## Readiness and limits

* ETH needs the original trusted V4 model, feature schema, training data and holdout predictions and the integrated prediction service. The reported 78.49% historical benchmark has not been reproduced in this checkout. BTC requires its own validated forecast producer. No trained BTC model ships here.
* Nine role views share deterministic calculations. They are not autonomous model instances. RSS coverage, sentiment, duplicate detection and regime rules are provisional. The lab requires at least 150 eligible settled observations per asset and never promotes models.
* Paper fills use top-of-book depth, assumed slippage and estimated fees. No partial fills, exchange routing or whole-account P&L reconciliation. Account display uses the existing read-only snapshot when available. Reserved capital is unavailable.
* Linux Python 3.12 checks covered the test suite, public market reads, worker startup, Streamlit health, page loading and paper controls. Windows PowerShell, private account access and trained model performance remain unverified.

See [architecture](ARCHITECTURE_TEAM.md) and [operating assumptions](TEAM_RUNBOOK.md).

## Model Intelligence and restart on Windows

Stop the old worker and dashboard with Ctrl+C in their terminals. If you used --halt, it persists until Resume paper. Keep local model, history, data/team and credential files in place. Resolve any Git conflicts or local changes before switching branches. From VS Code PowerShell with an existing .venv, run the following in order. Stop on any error.

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
git status --short --branch
git fetch origin
git switch team/paper-command-center
git pull --ff-only origin team/paper-command-center
git log -1 --oneline
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -v
.\.venv\Scripts\python.exe -m src.intelligence
```

The last command needs data/holdout_predictions_v4.csv from the original V4 training run. It reads the six saved probability columns, contract metadata, targets, settlement times, prices, spreads and volume. It writes data/team/eth_research.json and never fits an ETH model. Repeat after changing thresholds or inputs. If the holdout is unavailable, current and forward views can still run.

Start terminal 1 in that directory.

```powershell
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m src.team
```

Start terminal 2.

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
.\.venv\Scripts\python.exe -m streamlit run team_app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://127.0.0.1:8501 and choose Model Intelligence. The first synchronized observation shows six forecasts. The forward table needs newly recorded forecasts and finalized results. Pre-upgrade records lack the full forecast vector. Use the verification and safe shutdown commands above.

### How to interpret the research

* The V4 trainer picked the minimum mean walk-forward log loss before the final historical test. Raw Market was selected in the validated Windows bundle. Its probability comes from the market midpoint. The training criterion does not optimize net profit. The optional models/training_report_v4.json supplies per-method fold averages. The holdout has already been examined and is exploratory. Parity only checks reproducibility.
* Raw Market, Calibrated Market, ETH Only, Kalshi Only, Combined and Market Correction each retain their own probability in the journal for each matched ETH observation. Forward scoring deduplicates by ticker and completed minute and joins finalized outcomes. Classification scores use observations, which are correlated within a contract. UP precision uses a 50% cutoff. Calibration error is the count-weighted absolute forecast versus realized frequency gap in ten probability bins. Lower Brier and log loss are better.
* Each method gets an independent one-contract shadow strategy. Require the configured probability and net edge at signal time and recheck that edge with the original probability at the next recorded quote. Historical delay is exactly one minute. Forward delay is 10–100 seconds. Never cross a ticker or enter inside the closing buffer. Use recorded side asks with spread already included, spread and consistency limits, configured slippage and an estimated taker fee rounded up to cents. Historical positive volume is a liquidity proxy. Forward snapshots require displayed depth on both sides. No queue, partial-fill, market-impact or shared portfolio simulation. Forward replay uses current settings, even when paper entries were halted. Only the existing selected model can drive the separate paper ledger.
* EV is predicted payout less simulated cost per fill. Net is realized settlement payout less cost and fees. Profit factor divides gains by absolute losses and is blank without losses. Maximum drawdown tracks the cumulative settled dollar P&L from zero. Review trade counts alongside returns. A zero with no fills is no evidence of profitability.
* Equal mean averages six probabilities. Two inputs averages ETH Only and Kalshi Only. Compare the direction-agreement and disagreement subsets separately. Qualified rows require each model to have Brier below 0.25 on at least 30 earlier settled contracts in the same context. These are separate checks, not proof of statistical independence. Adaptive starts at Raw Market and chooses the lowest past Brier after 30 contracts per context. Context uses direction from the first observed price, expanding return volatility and five-minute time-remaining buckets. Only one score per ticker per bucket contributes, after settlement is known. No experiment promotes models. Reserve new untouched periods and forward paper results for confirmation.

### Optional read-only account monitor

Use an exchange read-only key. Keep KALSHI_API_KEY_ID and KALSHI_PRIVATE_KEY_PATH in the ignored local .env, with KALSHI_LIVE_TRADING_ENABLED=false. Use a private PEM outside Git. Never post the key or .env. The client supports RSA-PSS SHA-256 and retains legacy Ed25519 signing. Use one sync process. The balance-only path requests only GET /portfolio/balance. It cannot calculate position exposure or reserved capital. The full read-only snapshot remains available by omitting --balance-only.

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m src.account_sync --balance-only --once
```

After a successful check, keep this running in that terminal. Stop with Ctrl+C.

```powershell
.\.venv\Scripts\python.exe -m src.account_sync --balance-only --interval 30
```

### Local BTC inference and forward review

From the project root use a separate PowerShell terminal. Leave just one worker running. No credentials, deployment, model downloads or ETH retraining are required. The training command downloads public labels and candles and writes a new, timestamped run. Start the worker on this code first or restart it after updating.

```powershell
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
.\.venv\Scripts\python.exe -m src.btc_live
.\.venv\Scripts\python.exe -m src.forward_report
.\.venv\Scripts\python.exe -m src.paper_check
```

Training selects a **shadow** run. The worker reads its local pointer every BTC cycle, shows the forecast and records it without authorizing an entry. The first completed minute is required. Strategy Lab shows the run and holdout scores. Until a pointer exists the earlier independent prediction file route remains available. No BTC or ETH weights are committed. Public API errors or too few labels can interrupt training. Previous runs remain on disk.

Only after reviewing forward results, use the following optional commands for a specific eligible run. Choose one mode at a time. A new training run always returns BTC to shadow. These controls cannot submit real orders.

```powershell
$run = (Get-Content .\data\team\BTC\minute\current.json -Raw | ConvertFrom-Json).run
# Optional paper entries under all existing risk controls
.\.venv\Scripts\python.exe -m src.btc_live --paper $run
# Return to observation only
.\.venv\Scripts\python.exe -m src.btc_live --shadow $run
```

Independent XGBoost uses 61 consecutive closed BTC-USD bars, returns, ranges, relative volume, volatility, elapsed minute and change since the last pre-open close. The last feature is a proxy for change since opening, not the exchange's settlement index. The target is the finalized Kalshi result. All 14 observations from one contract stay together. Fit labels must already be known before each expanding validation split and before the final 20% holdout. The current contract must begin after all study outcomes were known.

The paper gate requires reload parity, at least 100 test contracts, three forward folds with Brier below 0.25, better holdout Brier and log loss than training prevalence, and 50+ first signals at 75% confidence or higher with at least 75% directional accuracy and an absolute confidence gap of at most ten percentage points. These screening thresholds are experimental. They do not establish profitability or full calibration. Repeated retraining on overlapping history is not independent validation.

One public run ending December 18, 2026 retained 497 of 500 contracts. The 397/100 chronological split produced 77.79% accuracy, 0.1504 Brier and 0.4574 log loss across 1,400 correlated test observations. The constant reference scored 55%, 0.2478 and 0.6887. First high-confidence signals won 76 of 95, averaging 82.09% confidence. These are directional outcomes without execution costs. See Performance Analytics for first observations against contemporaneous market midpoints, closed trades, fees, drawdown and skipped Chief proposals. Hypothetical skips use the first recorded one-unit ask plus slippage and rounded entry fee held to settlement. They ignore exits and cash constraints and never change the ledger. Older rows without cost assumptions are excluded from that estimate.

For ETH the live cache rechecks recent flat bars at Coinbase and records accepted revisions in data/live/candles/revisions.jsonl. It never substitutes a synthetic feature or edits historical predictions. Genuine flat bars still block incomplete V4 inputs. The report counts observed ticker-minutes and gaps and evaluates the quote midpoint during gaps as an observation-only alternative. A public five-day comparison found zero flat bars in 7,651 finalized one-minute candles. This is insufficient evidence to enable a fallback. Local live gaps may be more common.

News Intelligence shows last check time, dated item counts, acquisition route or failures. CoinDesk can use a publisher-filtered Google News index when direct RSS is unavailable. Cointelegraph remains separate. BLS items use timezone-aware RSS or Atom dates. A successful fetch does not guarantee a new headline or a timely signal.

### Optional independent BTC experiment

```powershell
Set-Location -LiteralPath 'C:\Users\19107\ETH-Kalshi-Bot-demo'
.\.venv\Scripts\python.exe -m src.btc_research
```

This fetches up to 500 settled KXBTC15M outcomes and public Coinbase BTC-USD minute candles. It uses only candles completed by minute five, with contiguous history, multi-horizon returns, volatility, volume and range. An XGBoost candidate uses the first 80% with a settlement cutoff before the final 20%. Each timestamped data/team/BTC/research directory holds raw data, features, candidate, predictions and scores. Strategy Lab shows the latest local report. No BTC signal file is written. This small test cannot establish profitability or replace forward validation. Repeated runs overlap.

### News and agent views

AI Team shows the latest worker cycle, actual model confidence when available, technical signal strength and deterministic decisions. News Intelligence includes ECB releases and a headline study. It compares both assets with up to 50 earlier events of matching category and sentiment, using price windows complete by first receipt. The reference is the last close before the publication minute. The endpoint rounds up to a completed minute. Volatility change uses 15 one-minute log returns in basis points. Missing observations stay blank. Headline sentiment, deduplication and asset tagging are heuristic. Feed failures reduce coverage. Price reactions are descriptive and do not establish causation.

### Shadow threshold lab and verified BTC activation

Run from the Windows project root after updating. Use the reviewed run ID and SHA-256 from its validation report. Do not retrain to activate a run. Activation requires a matching current pointer, model file, schema, reload parity and eligible report. The running worker reads the pointer each BTC cycle. Restart the worker and Streamlit after a code upgrade when positions are flat. The emergency stop persists.

```powershell
$env:KALSHI_LIVE_TRADING_ENABLED = 'false'
$run = Read-Host 'Reviewed BTC run ID'
$sha = Read-Host 'Reviewed BTC model SHA-256'
.\.venv\Scripts\python.exe -m src.btc_live --paper $run --expect-sha $sha
Get-Content .\data\team\BTC\minute\current.json
.\.venv\Scripts\python.exe -m src.shadow_lab
```

To stop new BTC paper entries and keep forecasting, run
` .\.venv\Scripts\python.exe -m src.btc_live --shadow $run `.
Existing positions remain under the worker's exit management.

Strategy Lab → Compare settled contracts calculates a read-only snapshot. Repeat for a fresh view. ETH coverage is split into all recorded ticker-minutes and those observed by the upgraded worker. A flat completed ETH candle now gets additional Coinbase rechecks around 30 and 50 seconds past the minute while necessary. Invalid windows remain blocked. No missing values are imputed.

Each BTC minute run and all six ETH methods are compared on the current portfolio journal. Current uses the saved thresholds. Conservative uses 75% and 3 cents, Balanced 70% and 2 cents, Higher activity 65% and 1.5 cents. Adaptive uses 80% and 5 cents during high volatility or spreads over 2 cents, otherwise 70% and 2.5 cents. These are shadow experiments only.

Accuracy, Brier and mean confidence minus accuracy use the first valid forecast per settled contract. After 30 ETH outcomes known strictly before opening, the selector uses lowest mean Brier over the latest 100 available contracts. Compare it to Paired Raw Market on the same windows. Last choice describes the most recent scored selection. No automatic promotion occurs.

The replay checks depth, spread, quote freshness and entry conditions, then rechecks the same side on a qualifying observation 10–100 seconds later. It uses current slippage and rounded taker fees. Each hypothetical strategy holds at most one unit per ticker to settlement. Shared budgets, stops and partial exits are excluded. Drawdown is measured in USD at settlement. Simulations are excluded from actual paper P&L. The 100 closed paper trade counter is a review milestone, never a trading target.
