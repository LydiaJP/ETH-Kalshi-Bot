# Paper runtime repair

## Resolved

- Paper has a single fractional simulation account and a transactional cash, position and event ledger. The ledger compounds verified Paper cash, estimates fees from the public series schedule, sizes against available cash and gross loss budgets, and requires enough displayed liquidity. Completed contracts and partial protective exits settle idempotently. A pending Demo position does not participate in Paper authorization.
- Existing Demo accounting stays in its original files. Existing Paper simulation accounts and trade history stay in their original database, and old positions can still settle.
- The dashboard and Paper entry gate recognize V4 predictions for their actual completed-minute window. Readiness is published after the publication boundary is rechecked, and contract rollover or missing inputs invalidates stale snapshots. Prediction history preserves existing CSV column layouts.
- Missing model and parity assets and an incomplete ETH candle warm-up are visible. Current market prices, Paper accounting, the dashboard and public research can run independently while prediction entries wait.
- The supervisor defaults to Main AI, Learning and News, and Dashboard. Demo is an explicit optional profile. Windows worker launchers inherit the profile and checkout-local configuration, and managed shutdown targets the validated process tree. The default profile forces the Demo write gate off.

## Verification

- `python -m pytest -q tests src` passed with 63 tests and 3 subtests.
- Live public ETH spot and twenty completed Coinbase one-minute candles were retrieved.
- The public Kalshi feed rolled from `KXETH15M-26DEC091115-15` to `KXETH15M-26DEC091130-30`. The new market published a complete first candle and 62 market features at the 16:16 UTC boundary. The production public order book returned both outcome sides and the series confirmed its quadratic fee schedule.
- The actual local supervisor started Paper, Learning and News, and Streamlit on Linux without Demo keys. Streamlit's health endpoint responded. Paper reported a reconciled $15 simulated balance and remained paused. Eight news feeds and two official economic calendars reported connected.
- The cloud checkout lacks the original Windows logs, V4 bundle, model schemas, parity fixtures and ETH warm-up seed. The live worker reported `V4_ASSETS_UNAVAILABLE`. No current model prediction, local parity pass or market-triggered Paper trade is claimed. Controlled fixtures verify the executable Paper paths without forced trades.
- No exchange orders or transfers were submitted in this repair.

## Production readiness checklist

- [x] Keep the existing production adapter GET-only and production transfers disabled. The local readiness command verifies both production POST and DELETE signing are blocked without using credentials.
- [x] Preserve separate production account snapshots and journal paths. Paper and optional Demo use their own balances and ledgers.
- [ ] Restore trusted local V4 assets and warm-up data, then complete the actual parity and schema checks.
- [ ] Observe sustained qualified Paper operation on Windows and validate the Windows supervisor's service lifecycle.
- [ ] Verify appropriately scoped production read-only credentials and audit a fresh, complete snapshot, available shard capital, fees, orders, positions, fills and settlements. Reconcile the existing live journal and account exposure.
- [ ] Verify authenticated production order transport, cancellation, partial fills, reconciliation and kill-switch behavior in an approved non-money environment before enabling write authorization.
- [ ] Require fresh, explicit authenticated operator approval, independently reviewed limits, and a verified emergency and recovery plan before any future production activation. This branch has no production write or transfer activation switch.
