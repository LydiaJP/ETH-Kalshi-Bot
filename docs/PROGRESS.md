# Progress and validation

See the [Paper runtime repair report](PAPER_RUNTIME.md) for the newer Paper-first changes and production readiness checklist.

## Completion checklist

- [x] Compared the archive with GitHub main at `880b4a1`. The archive supplied 74 active Python files absent on main. Retained 49 semantically equivalent shared Python files and the GitHub-only Streamlit theme. Integrated the archive's newer active implementations.
- [x] Mock-tested Demo contract compatibility, authenticated transport shape, fractional BUY and reduce-only SELL, partials, unavailable exits, rejected and duplicate submissions, interrupted recovery, verified cancellation of a resting bot order, settlement, verified funding, compounding and fee-inclusive risk limits.
- [x] Mock-tested authenticated Paper/Demo selection, Start, Pause, Resume and Emergency Stop in Streamlit. Both supervised entry paths use the persistent mode and safety state.
- [x] Tested three-service PowerShell supervision with inert subprocesses on Linux, including duplicate supervisor prevention, status, restart and clean shutdown.
- [x] Tested chronological challenger gating, calibration, synthetic promotion and rollback, frozen V4 output compatibility, news timestamp rules, deduplication and the 1/3/5/15/30-minute reaction pipeline.
- [x] Read-tested the eight public headline feeds and the two official calendar sources. Sampled matching public production and Demo KXETH15M contract metadata. No signed orders or transfers were sent.
- [x] Committed source, operating instructions and persistent project documentation on `codex/demo-trading-adaptive` and opened [pull request #1](https://github.com/LydiaJP/ETH-Kalshi-Bot/pull/1) for review. Main remains unchanged.
- [ ] Run the full Windows PowerShell lifecycle with the real local services.
- [ ] Run model parity with the existing V4 bundle, feature schemas and historical parity fixtures.
- [ ] Check the signed Demo account responses locally and complete a supervised real Demo order lifecycle before leaving the bot unattended.
- [ ] Accumulate genuine forward samples. No real-market profitability, superiority or calibrated news impact has been established.
- [ ] Validate a future remote deployment's OIDC identities, TLS, persistence, phone layout and continuous operation. No hosting was provisioned.

## Executed checks

- `python -m pytest -q tests src` on Python 3.12 — **56 passed, 3 subtests passed**. Uses synthetic model outputs, fixtures and mocked exchange responses.
- Full Streamlit AppTest smoke check passed for rendering Trading Control and Learning & News.
- `python -m src.trading_control` — **11/11 assertions passed**.
- `python -m src.app_preflight` — verified imports and safe configuration. Correctly reported the absent local inference and parity assets.
- PowerShell 7 Linux smoke check — started and stopped three mocked services, blocked a duplicate supervisor, checked persistent process status and verified that restart replaced all three process IDs. Windows execution is still a local integration check.
- Targeted secret scan on the staged source and existing Git history returned no private-key headers or common token patterns. No credential files, runtime state, model binaries, databases or historical datasets were included.

## Code changes and operating decisions

| Area | Primary files |
| --- | --- |
| Exchange execution, official reconciliation and recovery | `src/demo_client.py`, `src/demo_execution.py`, `src/demo_reconciliation.py`, `src/demo_recovery.py`, `src/demo_worker.py` |
| Fees, capital, funding, losses, settlement and safety | `src/demo_accounting.py`, `src/demo_policy.py`, `src/fractional_capital_sizer.py`, `src/trading_control.py`, `src/reliable_io.py`, `src/manual_transfer.py` |
| Preserved inference and simulated execution | `src/bot.py`, `src/paper_execution.py`, `src/live_kalshi_buffer.py`, `src/live_feature_engineering.py`, `src/live_prediction_engine.py` |
| Adaptive and news research | `src/adaptive_learning.py`, `src/research_intelligence.py`, `src/news_intelligence.py` |
| Dashboard and startup | `dashboard/app.py`, `dashboard/demo_panel.py`, `dashboard/research_panel.py`, `manage_ai.ps1`, `src/app_preflight.py`, `.env.example` |
| Offline verification | `tests/test_demo_worker.py`, `tests/test_demo_dashboard.py`, `tests/test_adaptive_news.py`, existing safety and shadow tests under `src/` |
| Archived | `prediction_engine.py`, `risk_manager.py` and `trade_executor.py` moved from `src/` to `archive/legacy_v1/` |
| Excluded from Git import | Duplicate dashboard trees, old backup files, generated source dumps, caches, local patch utilities and runtime data from the archive layout |

The authoritative file-by-file list is the development branch diff against `origin/main`. The default supervised worker count fell from 12 to 3. No CPU, latency or memory benchmark was run. Legacy V5 and profitability research remain opt-in. Their relative performance could not be ranked without the local evidence.

Learning retrains the ensemble weighting/calibration layer and tests fixed strategy alternatives. The base V4 booster files remain unchanged. News estimates use the first-seen timestamp and do not infer causality from headline/price correlation. Feed or calendar unavailability degrades research coverage. Additional labels and independent days are required for real promotions. Approximate FOMC release times are labeled.

The Demo write gate defaults to off; the dashboard still requires explicit Start after activation. Ambiguous requests remain blocked until authenticated exchange evidence resolves them. Unexplained cash changes, imported account activity that cannot be matched to a journal, and unsupported settlement responses remain blocked. The local read check should confirm that the Demo account supports the documented fixed-point and settlement formats. Production write signing and money transfers remain disabled.
