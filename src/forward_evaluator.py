"""Read-only forward research. Run: python -m src.forward_evaluator"""
import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / 'data/live/predictions/prediction_history.csv'
OUTPUT = ROOT / 'data/forward_evaluation'
MODELS = ['probability_' + x for x in ('raw_market', 'calibrated_market', 'eth_only', 'kalshi_only', 'combined', 'market_correction')]
FINAL = {'finalized', 'settled'}


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8', newline='') as f:
            f.write(content)
        for attempt in range(6):
            try:
                os.replace(name, path)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.1 * 2**attempt)
    finally:
        Path(name).unlink(missing_ok=True)


def save_json(path, value):
    atomic_write(path, json.dumps(value, indent=2, allow_nan=False))


def official(market, ticker):
    if market.get('ticker') != ticker:
        raise ValueError('Settlement ticker mismatch')
    status = str(market.get('status', '')).lower()
    outcome = str(market.get('result', '')).upper()
    if status not in FINAL or outcome not in {'YES', 'NO'}:
        return None
    return {'ticker': ticker, 'outcome': outcome, 'market_status': status,
            'received_at': pd.Timestamp.now(tz='UTC').isoformat(),
            'source': 'Kalshi market API'}


def prepare(df):
    required = ['ticker', 'decision_time', 'timestamp', 'contract_start', 'contract_end', 'ready', 'prediction_parity_passed', 'mode', 'live_trading_enabled'] + MODELS
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    df = df.copy()
    for c in ['decision_time', 'timestamp', 'contract_start', 'contract_end']:
        df[c] = pd.to_datetime(df[c], utc=True, errors='coerce', format='mixed')
    for c in MODELS:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    flag = lambda c, v: df[c].astype(str).str.lower().eq(v)
    valid = (df.ticker.astype(str).str.startswith('KXETH15M-') &
             flag('ready', 'true') & flag('prediction_parity_passed', 'true') &
             flag('mode', 'paper') & flag('live_trading_enabled', 'false') &
             (df.contract_start <= df.decision_time) &
             (df.decision_time <= df.timestamp) & (df.timestamp < df.contract_end))
    for c in MODELS:
        valid &= df[c].between(0, 1)
    df = df.loc[valid].sort_values('timestamp').drop_duplicates(['ticker', 'decision_time'], keep='first')
    return df


def evaluate(client, history=HISTORY, output=OUTPUT, refresh=False):
    raw = pd.read_csv(history)
    df = prepare(raw)
    now = pd.Timestamp.now(tz='UTC')
    cache_path = output / 'settlements.json'
    cache = json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
    statuses, outcomes = [], []
    for ticker, group in df.groupby('ticker', sort=True):
        state = {'ticker': ticker, 'observations': len(group), 'status': '', 'error': ''}
        try:
            if group.contract_end.nunique() != 1 or group.contract_start.nunique() != 1:
                raise ValueError('Conflicting contract timestamps')
            if group.contract_end.iloc[0] > now:
                state['status'] = 'NOT_CLOSED'
            else:
                record = cache.get(ticker)
                if refresh or not record:
                    market = client.get_market(ticker)
                    record = official(market, ticker)
                    if record:
                        close = pd.to_datetime(market.get('close_time'), utc=True, errors='coerce')
                        if pd.isna(close) or close != group.contract_end.iloc[0]:
                            raise ValueError('Official close time missing or mismatched')
                        record['close_time'] = close.isoformat()
                        cache[ticker] = record
                        save_json(cache_path, cache)
                    time.sleep(.15)
                if record:
                    if (record.get('ticker') != ticker or record.get('outcome') not in {'YES','NO'} or record.get('market_status') not in FINAL or pd.to_datetime(record.get('close_time'), utc=True, errors='coerce') != group.contract_end.iloc[0]):
                        raise ValueError('Invalid cached settlement')
                    outcomes.append(record)
                    state['status'] = 'EVALUATED'
                else:
                    state['status'] = 'AWAITING_FINAL_RESULT'
        except Exception as exc:
            state['status'] = 'ERROR'
            state['error'] = str(exc)
        statuses.append(state)
        print(ticker, state['status'], state['error'])
    settlement = pd.DataFrame(outcomes, columns=['ticker','outcome','market_status','received_at','source','close_time'])
    joined = df.merge(settlement, on='ticker', how='inner', validate='many_to_one')
    joined['target'] = joined.outcome.eq('YES').astype(int)
    joined['minutes_to_close'] = (joined.contract_end - joined.timestamp).dt.total_seconds()/60
    joined['contract_weight'] = 1 / joined.groupby('ticker')['ticker'].transform('size')
    status_df = pd.DataFrame(statuses, columns=['ticker','observations','status','error'])
    summary = {'generated_at': now.isoformat(), 'raw_predictions': len(raw), 'valid_unique_predictions': len(df), 'unique_contracts': int(df.ticker.nunique()), 'evaluated_predictions': len(joined), 'evaluated_contracts': int(joined.ticker.nunique()), 'contract_status_counts': {str(k):int(v) for k,v in status_df.status.value_counts().items()}, 'live_trading_enabled': False}
    save_json(cache_path, cache)
    atomic_write(output/'evaluated_predictions.csv', joined.to_csv(index=False))
    atomic_write(output/'contract_status.csv', status_df.to_csv(index=False))
    save_json(output/'evaluation_summary.json', summary)
    print(json.dumps(summary, indent=2))
    return summary


def self_test():
    ticker = 'KXETH15M-TEST'
    assert official({'ticker':ticker,'status':'finalized','result':'yes'},ticker)['outcome']=='YES'
    assert official({'ticker':ticker,'status':'settled','result':'no'},ticker)['outcome']=='NO'
    assert official({'ticker':ticker,'status':'active','result':'yes'},ticker) is None
    assert official({'ticker':ticker,'status':'finalized','result':''},ticker) is None
    try:
        official({'ticker':'wrong'},ticker)
    except ValueError:
        pass
    else:
        raise AssertionError('Ticker mismatch accepted')
    row = dict(ticker=ticker, decision_time='2026-01-01T00:01:00Z', timestamp='2026-01-01T00:01:15Z', contract_start='2026-01-01T00:00:00Z', contract_end='2026-01-01T00:15:00Z', ready=True, prediction_parity_passed=True, mode='paper', live_trading_enabled=False)
    row.update({c:.6 for c in MODELS})
    class Fake:
        calls=0
        def get_market(self,t):
            self.calls+=1
            return dict(ticker=t,status='finalized',result='yes',close_time=row['contract_end'])
    with tempfile.TemporaryDirectory() as folder:
        root=Path(folder); history=root/'history.csv'; output=root/'out'
        pd.DataFrame([row,row,dict(row, timestamp=row['contract_end']),dict(row,ready=False)]).to_csv(history,index=False)
        client=Fake()
        result=evaluate(client,history,output)
        assert result['evaluated_predictions']==1 and result['evaluated_contracts']==1
        assert pd.read_csv(output/'evaluated_predictions.csv').target.iloc[0]==1
        evaluate(client,history,output)
        assert client.calls==1
    print('OFFLINE TESTS PASSED; production files untouched')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test',action='store_true')
    parser.add_argument('--refresh-settlements',action='store_true')
    args=parser.parse_args()
    if args.test:
        self_test(); return
    from src.kalshi_client import KalshiClient
    client=KalshiClient()
    try:
        evaluate(client,refresh=args.refresh_settlements)
    finally:
        client.session.close()


if __name__=='__main__':
    main()
