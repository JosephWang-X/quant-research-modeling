"""真实 SIP 对账曾出现的价格精度误报与漏事件回归。"""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import round6_parity as r  # noqa: E402


@pytest.mark.parametrize(
    "symbol,entry,exit_,engine_price,native_price,exit_tick",
    [
        ("AAPL/USD", "2024-08-28", "2024-09-03", 222.65966197625002, 222.6597, 0.001),
        ("AMD/USD", "2025-08-29", "2025-08-29", 163.744836625, 163.7449, 0.0001),
    ],
)
def test_real_stop_prices_use_entry_tick_and_stop_rounding(
    symbol, entry, exit_, engine_price, native_price, exit_tick
):
    event = {"symbol": symbol, "session": exit_, "phase": "intraday", "shares": 1,
             "fee": 0.2, "reason": "stop_intraday"}
    native = {**event, "entry_session": entry, "price": native_price}
    engine = {**event, "price": engine_price}
    ticks = pd.Series([0.0001] if entry == exit_ else [0.0001, exit_tick],
                      index=pd.to_datetime([entry] if entry == exit_ else [entry, exit_], utc=True))
    rows, summary = r.reconcile_events([native], [engine], {symbol: ticks})
    assert rows[0]["tick"] == 0.0001
    assert rows[0]["tick_residual"] == 0
    assert summary["price_model_match"]


def test_unmatched_engine_event_cannot_disappear_in_zip_comparison():
    event = {"symbol": "A/USD", "session": "2024-01-02", "phase": "entry"}
    rows, summary = r.reconcile_events([], [event], {})
    assert len(rows) == 1
    assert summary["errors"]
    assert not summary["price_model_match"]


def test_integer_candles_use_offline_market_tick_fallback():
    ticks = pd.Series([float("nan")], index=pd.to_datetime(["2024-01-01"], utc=True))
    assert r.tick_at(ticks, "2024-01-02") == 0.01


def test_uncleared_entry_reads_recorded_trade_fee_without_inventing_order():
    entry = {"pair": "B/USD", "amount": 98, "stake": 9804.9, "fee_open": 7.31 / 9804.9}
    native = {"trades": [], "terminal_uncleared": {"B/USD": {"amount": 98}},
              "sessions": [{"session": "2024-01-03", "entries": [entry],
                            "opening_exits": [], "intraday_stops": []}]}
    event = r.native_events(native)[0]
    assert event["price"] == 100.05
    assert event["fee"] == 7.31
    assert event["fee_source"] == "session_trade"
    assert event["trade_snapshot_found"] and not event["order_found"]
