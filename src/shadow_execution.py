"""Observation only: no database or order API access."""
import json
import time
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy
from src.stream_execution import read_book, StreamUnavailable

OUTPUT = Path(__file__).resolve().parents[1] / 'data/live/shadow/decisions.jsonl'

def evaluate(risk, liquidity_check, signal, prediction, account, account_id, rest_quote, rest_book, rest_candidate, reader=read_book):
    row = dict(timestamp=datetime.now(timezone.utc).isoformat(), signal_id=signal['signal_id'], ticker=signal['ticker'], account_id=account_id, signal=deepcopy(signal), account=deepcopy(account), rest_quote=rest_quote, rest_candidate=rest_candidate, mode='shadow', live_trading_enabled=False)
    if rest_candidate['approved']:
        row['rest_liquidity'] = liquidity_check(rest_book, rest_candidate['side'], rest_candidate['entry_price'], rest_candidate['quantity'])
    row['rest_approved'] = bool(rest_candidate['approved'] and row.get('rest_liquidity', {}).get('sufficient'))
    try:
        for attempt in range(3):
            try:
                book = reader(signal['ticker'], signal['contract_end'])
                break
            except StreamUnavailable as exc:
                if str(exc) != 'FILES_UNAVAILABLE' or attempt == 2:
                    raise
                time.sleep(.02)
        now = datetime.now(timezone.utc)
        quote = dict(ticker=signal['ticker'], timestamp=signal['execution_time'], received_at=book['received_at'], yes_ask=max(float(prediction['yes_ask']),book['yes_ask']), no_ask=max(float(prediction['no_ask']),book['no_ask']), valid_quote=True)
        row.update(stream_quote=quote, sequence=book['sequence'], book_age_seconds=book['book_age_seconds'], read_retries=attempt)
        candidate = risk.evaluate_execution(deepcopy(signal), quote, deepcopy(account), account_id, now)
        row['stream_candidate'] = candidate
        if candidate['approved']:
            row['stream_liquidity'] = liquidity_check(book,candidate['side'],candidate['entry_price'],candidate['quantity'])
        row['stream_approved'] = bool(candidate['approved'] and row.get('stream_liquidity',{}).get('sufficient'))
        row['stream_reason'] = ('APPROVED' if row['stream_approved'] else 'INSUFFICIENT_ORDERBOOK_LIQUIDITY' if candidate['approved'] else candidate['reason'])
        row['status'] = 'COMPARED'
        row['approval_agreement'] = row['rest_approved'] == row['stream_approved']
    except StreamUnavailable as exc:
        row.update(status='BLOCKED',stream_approved=False,stream_reason=str(exc), underlying_error=repr(exc.__cause__) if exc.__cause__ else None)
    return row

def record(row):
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with OUTPUT.open('a',encoding='utf-8') as f:
        f.write(json.dumps(row,default=str,allow_nan=False)+'\n')
