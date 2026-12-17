"""BASE-02 月度横截面动量测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import base02_xs_momentum as base02  # noqa: E402


def sessions(start: str, end: str) -> pd.DatetimeIndex:
    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(start_date=start, end_date=end)
    index = pd.DatetimeIndex(schedule.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    return pd.DatetimeIndex(sorted(set(index.date)))


def make_universe() -> dict[str, pd.DataFrame]:
    idx = sessions("2023-01-03", "2024-04-01")
    frames = {}
    for i in range(12):
        price = 100.0
        rows = []
        for day in idx:
            if i < 6:
                price *= 1.002
            else:
                price *= 0.999
            rows.append({"open": price, "close": price})
        frames[f"S{i:02d}/USD"] = pd.DataFrame(rows, index=idx)
    return frames


def test_positive_momentum_selected_with_cash_buffer() -> None:
    frames = make_universe()
    result = base02.run(
        frames,
        start=pd.Timestamp("2024-01-02"),
        end=pd.Timestamp("2024-04-01"),
        initial_cash=100000,
        top_n=10,
        weight=0.10,
        fee_pct=0.0005,
        fee_min=0.20,
        slippage_bps=5.0,
        terminal_liquidate=False,
    )
    held = set(result["final_positions"])
    # 只有前 6 只上涨，后 6 只不应入选
    assert held == {f"S{i:02d}/USD" for i in range(6)}
    assert result["final_value"] > 0
    assert result["cash"] > 35000  # 6 × 10000 仓位后仍有大量现金
    assert result["total_fees"] > 0


def test_missing_open_keeps_position(monkeypatch) -> None:
    """卖出日缺开盘价时，持仓与待执行退出必须保留，不能被 pop 后丢失。"""
    idx = sessions("2023-01-03", "2024-04-01")
    a = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    a.loc[pd.Timestamp("2024-02-01"), "open"] = float("nan")
    b = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    frames = {"A/USD": a, "B/USD": b}
    calls = {"n": 0}

    def fake_targets(frames, signal_day, top_n):
        calls["n"] += 1
        return ["A/USD"] if calls["n"] == 1 else []

    monkeypatch.setattr(base02, "signal_targets", fake_targets)
    result = base02.run(
        frames, pd.Timestamp("2024-01-02"), pd.Timestamp("2024-04-01"),
        100000, 2, 0.10, 0.0005, 0.20, 5.0, terminal_liquidate=False,
    )
    assert result["final_positions"].get("A/USD", 0) == 0
    snapshot = next(
        s for s in result["rebalance_snapshots"] if s["session"] == "2024-02-01"
    )
    # 缺价当刻持仓不能消失，也不能记录卖出
    assert snapshot["positions_after"].get("A/USD", 0) > 0
    assert not any(
        o["session"] == "2024-02-01" and o["symbol"] == "A/USD" and o["side"] == "sell"
        for o in result["orders"]
    )
    # 价格恢复后的下一个调仓日才允许卖出
    assert any(
        o["session"] == "2024-03-01" and o["symbol"] == "A/USD" and o["side"] == "sell"
        for o in result["orders"]
    )


def test_full_mode_rebalances_to_target(monkeypatch) -> None:
    """full 模式应卖出超配，hold 模式保留旧仓位不回补。"""
    idx = sessions("2023-01-03", "2024-04-01")
    a = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    # 两次调仓之间 A 上涨，导致持仓市值超过 10% 目标
    a.loc[a.index > pd.Timestamp("2024-01-15"), ["open", "close"]] = 200.0
    b = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    frames = {"A/USD": a, "B/USD": b}
    calls = {"n": 0}

    def fake_targets(frames, signal_day, top_n):
        calls["n"] += 1
        return ["A/USD"] if calls["n"] == 1 else ["A/USD", "B/USD"]

    monkeypatch.setattr(base02, "signal_targets", fake_targets)
    full = base02.run(
        frames, pd.Timestamp("2024-01-02"), pd.Timestamp("2024-04-01"),
        100000, 2, 0.10, 0.0005, 0.20, 5.0, mode="full", terminal_liquidate=False,
    )
    calls["n"] = 0
    hold = base02.run(
        frames, pd.Timestamp("2024-01-02"), pd.Timestamp("2024-04-01"),
        100000, 2, 0.10, 0.0005, 0.20, 5.0, mode="hold", terminal_liquidate=False,
    )
    full_sells = [o for o in full["orders"] if o["symbol"] == "A/USD" and o["side"] == "sell"]
    hold_sells = [o for o in hold["orders"] if o["symbol"] == "A/USD" and o["side"] == "sell"]
    assert full_sells
    assert not hold_sells


def test_terminal_liquidation_and_exposure_fields() -> None:
    frames = make_universe()
    result = base02.run(
        frames,
        start=pd.Timestamp("2024-01-02"),
        end=pd.Timestamp("2024-04-01"),
        initial_cash=100000,
        top_n=10,
        weight=0.10,
        fee_pct=0.0005,
        fee_min=0.20,
        slippage_bps=5.0,
    )
    assert result["terminal_liquidate"] is True
    assert result["final_positions"] == {}
    assert result["cash_ratio_end"] == pytest.approx(1.0)
    assert result["orders"][-1]["side"] == "sell"
    assert 0.0 <= result["exposure_days"] <= 1.0
    assert 0.0 <= result["avg_market_exposure"] <= 1.0


def test_future_close_does_not_change_open_orders(monkeypatch) -> None:
    """执行日当天收盘价属于未来信息，不能影响当天开盘的预算与股数。"""
    idx = sessions("2023-01-03", "2024-04-01")

    def frames_with_close(close: float) -> dict[str, pd.DataFrame]:
        a = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
        a.loc[pd.Timestamp("2024-03-01"), "close"] = close
        b = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
        return {"A/USD": a, "B/USD": b}

    calls = {"n": 0}

    def fake_targets(frames, signal_day, top_n):
        calls["n"] += 1
        return ["A/USD"] if calls["n"] == 1 else ["A/USD", "B/USD"]

    monkeypatch.setattr(base02, "signal_targets", fake_targets)
    first = base02.run(
        frames_with_close(100.0), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-04-01"),
        100000, 2, 0.10, 0.0005, 0.20, 5.0, terminal_liquidate=False,
    )
    calls["n"] = 0
    second = base02.run(
        frames_with_close(1000.0), pd.Timestamp("2024-01-02"), pd.Timestamp("2024-04-01"),
        100000, 2, 0.10, 0.0005, 0.20, 5.0, terminal_liquidate=False,
    )
    assert first["final_positions"]["B/USD"] == pytest.approx(
        second["final_positions"]["B/USD"]
    )


def test_no_selection_when_all_negative() -> None:
    idx = sessions("2023-01-03", "2024-04-01")
    negative = {}
    for i in range(12):
        price = 300.0
        rows = []
        for _ in idx:
            price *= 0.999
            rows.append({"open": price, "close": price})
        negative[f"S{i:02d}/USD"] = pd.DataFrame(rows, index=idx)
    result = base02.run(
        negative,
        start=pd.Timestamp("2024-01-02"),
        end=pd.Timestamp("2024-04-01"),
        initial_cash=100000,
        top_n=10,
        weight=0.10,
        fee_pct=0.0005,
        fee_min=0.20,
        slippage_bps=5.0,
        terminal_liquidate=False,
    )
    assert result["final_positions"] == {}
    assert result["cash"] == 100000
