# Functional and technical requirements

## Trading and account operations

- Paper uses independent simulated capital and working dashboard controls. Demo uses a separate Demo-only adapter and authenticated balance, positions, quotes and settlement reads. Live mode retains future architecture and is visibly locked. Production authentication remains read-only.
- Monitor ETH, active 15-minute KXETH15M markets, spread, book depth and feature freshness. Match ticker, event, time window, strike, resolution rules and binary outcome semantics before consuming production-derived predictions.
- Emit BUY, SELL, HOLD and WAIT with probability, confidence, net edge and rationale. Reuse the trained V4 technical indicators and features, and avoid forced trades, martingale, unneeded retraining or historical downloads.
- Size fractional orders to the lesser of executable depth, verified available cash, at most 10% fee-inclusive allocation and remaining daily/cumulative loss allowances. Keep one simultaneous position. Use a 7.5% minimum net edge, $3 daily loss limit and $5 cumulative loss limit. Trigger protection at 50% of cost, independently of prediction availability. Trade beyond $100 when otherwise permitted.
- Use Demo BUY and reduce-only SELL limit orders, verify or cancel any residual where applicable, account for partials, and protect safely with missing liquidity. Preserve test-order caps until cumulative protection and lifecycles pass tests. Persist intents, stable client IDs, reconciled fees and updates. Recover after interrupted requests without duplicating ambiguous writes.
- Persist opening capital, trade cash flows, separately verified funding in/out, mark-to-market estimates, realized P&L, fees, settlements and milestones. Automatically compound when verified cash changes. Deposits, withdrawals and restarts preserve risk history.

## Dashboard and operation

- Preserve the dark terminal visual identity. Provide a mobile-usable streamlined navigation and a shared, persistent authenticated mode selector, Start/Resume, Pause, Emergency Stop, explicit reset and permitted risk settings. Dashboard sessions do not run the trading loop.
- Expose capital, reserves, equity, daily and aggregate realized P&L, unrealized estimate, funding, fees, growth and milestone. Show positions, completed trades, entry/exit price, history, win rate, average win/loss, profit factor and drawdown. Mark incomplete or stale evidence.
- Display ETH price, contract strike/countdown, bid/ask or executable quote indication, AI probabilities/confidence, decisions, sizing, reasons and freshness. Expose API, data, AI, account-sync, reconciliation and worker health.
- One PowerShell launcher validates dependencies, config and environment, starts essential market data, prediction, dashboard and trading/account synchronization, suppresses duplicate processes and supervises failures. Support status, stop and restart. Research services remain opt-in when they add measurable value.
- Prepare authenticated remote desktop/mobile monitoring and controls for multiple authorized people, with the worker and dashboard sharing persistent state. Prefer free services if appropriate. Do not purchase hosting or treat Streamlit-only hosting as continuous background execution.

## Adaptive learning

- Collect real-time observations, skipped/accepted opportunities and official outcomes. Match historical regimes and patterns, detect drift, learn from new labels and dynamically weight validated models. Recalibrate probabilities without changing safety limits.
- Fit/retrain periodically only after adequate new outcomes. Compare chronological, unseen champion/challenger predictions and predeclared entry/exit policies using fees, spreads, liquidity, conservative slippage, calibration and net profitability. Control leakage, overfitting and small-sample reactions. Promote only after forward validation and automatically roll back a persistently underperforming champion. Keep active risk fixed and display adaptation evidence, patterns and history.

## News intelligence

- Collect relevant Ethereum, Bitcoin, ETF, Fed/rates, inflation/employment, regulation, exploit, institutional, geopolitics/economic and community news from curated free feeds and official calendars. No paid service or per-item LLM calls by default.
- Persist publication and first-ingestion timestamps. Deduplicate, score relevance credibility impact and sentiment, classify events, decay signals, detect fresh unexpected events, track scheduled releases and report source health. Treat text as data only.
- Track ETH price reactions over 1, 3, 5, 15 and 30 minutes and inspect historical sentiment/reaction correlations and BTC/ETH correlation. Decision-time joins must exclude later publications and ingestion. Use validated features in a news shadow challenger. Compare against technical-only by calibration, accuracy and net economics before promotion. Optional bounded new-entry pauses can respond to material unpriced events. Existing positions retain protection.
- Show headlines, sentiment, upcoming events, reaction analysis and any news-related trade pauses.

## Cleanup, validation and delivery

- Compare the ZIP and existing GitHub source. Prefer current validated modules and remove unsupported active duplication while preserving useful research and Windows/VS Code workflows. Centralize settings, standardize error handling, reduce redundant requests/workers and document performance measurements and limitations.
- Test mocked BUY/SELL/settlement, recovery, risks, sizing, execution errors, orders/positions/cash, protection, dashboard actions, authentication isolation, prediction/data, adaptive/news leakage and startup/shutdown. Clearly separate fixture passes from tests requiring trained assets, actual Demo access or Windows.
- Commit code and project documents to a separate branch and open a review PR. Preserve main. Document changed/archived modules, services, installation/start/update commands, configuration and migrations, test results, measurable changes and remaining blockers.
