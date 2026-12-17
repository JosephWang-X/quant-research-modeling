"""执行层复核问题的回归测试（R1–R5）。

对应 reports/06-review-and-next-plan.md：
- R1 全局时钟与股票 session 错位
- R2 市价单被区间判定拒绝
- R3 入场费用按预算而非实际成交额
- R4 审计放过 NaN/缺失字段
- R5 数据校验缺少时间升序等检查
"""

from __future__ import annotations

import json
import math
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import audit_backtest  # noqa: E402
import base00_buyhold  # noqa: E402
import check_data  # noqa: E402

from freqtrade.optimize.backtesting import (  # noqa: E402
    HIGH_IDX,
    LOW_IDX,
    market_order_fills,
    research_entry_amounts,
    stock_session_open,
)


# ---------------------------------------------------------------- R1
def test_session_open_winter() -> None:
    # 2024-01-16 05:00 UTC 的纽约 session 是 01-16，开盘为 14:30 UTC（EST）
    event = stock_session_open(pd.Timestamp("2024-01-16 05:00:00+00:00"))
    assert event.isoformat() == "2024-01-16T14:30:00+00:00"


def test_session_open_summer() -> None:
    # 2024-07-16 04:00 UTC 的纽约 session 是 07-16，开盘为 13:30 UTC（EDT）
    event = stock_session_open(pd.Timestamp("2024-07-16 04:00:00+00:00"))
    assert event.isoformat() == "2024-07-16T13:30:00+00:00"


def test_session_open_naive_timestamp_treated_as_utc() -> None:
    event = stock_session_open(pd.Timestamp("2024-01-16 05:00:00"))
    assert event.isoformat() == "2024-01-16T14:30:00+00:00"


def test_sync_pair_index_skips_preheat_rows() -> None:
    from datetime import datetime as dt, timedelta

    from freqtrade.optimize.backtesting import Backtesting

    inst = object.__new__(Backtesting)
    inst.timeframe_td = timedelta(days=1)
    data = {
        "SPY/USD": [
            [dt(2024, 1, 2), 1.0],
            [dt(2024, 1, 3), 1.0],
            [dt(2024, 1, 5), 1.0],
        ]
    }
    # current_time=01-04 对应处理 01-03 的 bar，01-02 预热行应被跳过
    assert inst._sync_pair_index(data, "SPY/USD", 0, dt(2024, 1, 4)) == 1
    assert inst._sync_pair_index(data, "SPY/USD", 0, dt(2024, 1, 6)) == 2


# ---------------------------------------------------------------- R2
def row_with_range(low: float, high: float) -> tuple:
    row = [0.0] * 11
    row[LOW_IDX] = low
    row[HIGH_IDX] = high
    return tuple(row)


def test_market_buy_fills_outside_range() -> None:
    # 滑点后的市价买单 100.05 不在 [100, 100] 内，仍应成交
    assert market_order_fills(100.05, row_with_range(100, 100), "market") is True


def test_market_sell_fills_outside_range() -> None:
    assert market_order_fills(99.95, row_with_range(100, 100), "market") is True


def test_limit_order_still_requires_range() -> None:
    assert market_order_fills(100.05, row_with_range(100, 100), "limit") is False
    assert market_order_fills(100.0, row_with_range(100, 100), "limit") is True


# ---------------------------------------------------------------- R3
def test_entry_fee_uses_notional_not_budget() -> None:
    amount, notional, fee = research_entry_amounts(
        stake_amount=100000.0,
        price=100.56,
        fee_pct=0.0005,
        fee_min=0.20,
        amount_precision=1e-9,
    )
    # 理论可投资上限 B/(1+f)=99950.025；费用取整到分后实际略低
    assert 99950.0 <= notional <= 99950.025 + 1e-6
    # max(0.20, 99950 × 0.0005) = 49.975 -> 四舍五入到分 = 49.98
    assert fee == pytest.approx(49.98, abs=1e-9)
    assert amount * 100.56 == pytest.approx(notional, rel=0, abs=1e-6)
    assert notional + fee <= 100000.0 + 1e-9


def test_entry_fee_minimum_dominates() -> None:
    amount, notional, fee = research_entry_amounts(
        stake_amount=100.0,
        price=10.0,
        fee_pct=0.0005,
        fee_min=0.20,
        amount_precision=1e-9,
    )
    assert fee == pytest.approx(0.20)
    assert notional + fee <= 100.0 + 1e-9


def test_entry_rejected_when_budget_too_small() -> None:
    amount, notional, fee = research_entry_amounts(
        stake_amount=0.10,
        price=10.0,
        fee_pct=0.0005,
        fee_min=0.20,
        amount_precision=1e-9,
    )
    assert amount == 0.0
    assert notional == 0.0
    assert fee == 0.0


def test_base00_uses_same_cost_formula() -> None:
    expected = research_entry_amounts(100000.0, 100.56, 0.0005, 0.20, 1e-9)
    result = base00_buyhold.compute_entry_cost(100000.0, 100.56, 0.0005, 0.20, 1e-9)
    assert result["notional"] == pytest.approx(expected[1], abs=1e-6)
    assert result["fee"] == pytest.approx(expected[2], abs=1e-9)
    assert result["shares"] == pytest.approx(expected[0], rel=0, abs=1e-9)


# ---------------------------------------------------------------- R4
def make_audit_zip(path: Path, trades: list[dict]) -> Path:
    payload = {"strategy": {"S": {"trades": trades}}, "strategy_comparison": []}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("result.json", json.dumps(payload))
        archive.writestr("result_config.json", json.dumps({}))
    return path


def audit_trade() -> dict:
    return {
        "pair": "AAPL/USD",
        "enter_tag": "t",
        "exit_reason": "exit_signal",
        "open_date": "2024-01-03 14:30:00",
        "close_date": "2024-01-10 14:30:00",
        "open_rate": 100.0,
        "close_rate": 110.0,
        "amount": 10.0,
        "stake_amount": 1000.0,
        "fee_open": 0.001,
        "fee_close": 0.001,
        "profit_abs": 97.9,
        "is_open": False,
    }


def run_audit(zip_path: Path, out: Path) -> int:
    old_argv = sys.argv
    sys.argv = [
        "audit_backtest.py",
        "--zip",
        str(zip_path),
        "--strategy",
        "S",
        "--out",
        str(out),
    ]
    try:
        return audit_backtest.main()
    finally:
        sys.argv = old_argv


def test_audit_rejects_nan_close_rate(tmp_path: Path) -> None:
    trade = audit_trade()
    trade["close_rate"] = float("nan")
    zip_path = make_audit_zip(tmp_path / "r.zip", [trade])
    assert run_audit(zip_path, tmp_path / "a.csv") != 0


def test_audit_rejects_nan_profit(tmp_path: Path) -> None:
    trade = audit_trade()
    trade["profit_abs"] = float("nan")
    zip_path = make_audit_zip(tmp_path / "r.zip", [trade])
    assert run_audit(zip_path, tmp_path / "a.csv") != 0


def test_audit_rejects_missing_amount(tmp_path: Path) -> None:
    trade = audit_trade()
    del trade["amount"]
    zip_path = make_audit_zip(tmp_path / "r.zip", [trade])
    assert run_audit(zip_path, tmp_path / "a.csv") != 0


# ---------------------------------------------------------------- R5
def nyse_sessions(start: str, end: str) -> list[pd.Timestamp]:
    import pandas_market_calendars as mcal

    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(start_date=start, end_date=end)
    index = pd.DatetimeIndex(schedule.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    return [pd.Timestamp(d) for d in sorted(set(index.date))]


def make_bars(sessions: list[pd.Timestamp]) -> pd.DataFrame:
    rows = []
    close = 100.0
    for session in sessions:
        rows.append(
            {
                "date": session.tz_localize("America/New_York").tz_convert("UTC"),
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1_000_000.0,
            }
        )
        close *= 1.001
    return pd.DataFrame(rows)


def write_case(tmp_path: Path, frame: pd.DataFrame) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    frame.to_feather(data_dir / "AAPL_USD-1d.feather")
    config = tmp_path / "stocks.json"
    config.write_text(
        json.dumps({"exchange": {"pair_whitelist": ["AAPL/USD"]}}), encoding="utf-8"
    )
    return data_dir, config


def run_check(tmp_path: Path, data_dir: Path, config: Path, *extra: str) -> int:
    argv = [
        "check_data.py",
        "--data-dir",
        str(data_dir),
        "--config",
        str(config),
        "--extra-symbols",
        "",
        "--start",
        "2024-01-02",
        "--end",
        "2024-02-01",
        "--out-prefix",
        str(tmp_path / "reports" / "check"),
        *extra,
    ]
    old_argv = sys.argv
    sys.argv = argv
    try:
        return check_data.main()
    finally:
        sys.argv = old_argv


def test_reversed_dates_fail(tmp_path: Path) -> None:
    frame = make_bars(nyse_sessions("2024-01-02", "2024-02-01")).iloc[::-1]
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config) == 1


def test_explicit_missing_config_fails(tmp_path: Path) -> None:
    frame = make_bars(nyse_sessions("2024-01-02", "2024-02-01"))
    data_dir, _ = write_case(tmp_path, frame)
    missing = tmp_path / "nope.json"
    assert run_check(tmp_path, data_dir, missing) == 2


def test_insufficient_preheating_fails(tmp_path: Path) -> None:
    # 文件只覆盖计分区间，计分开始前没有 252 根预热
    frame = make_bars(nyse_sessions("2024-01-02", "2024-02-01"))
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config, "--min-preheat-bars", "252") == 1
