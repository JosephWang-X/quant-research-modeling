"""策略引擎与共享账本的约束测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import strategy_engine as eng  # noqa: E402


def make_frame(
    sessions: pd.DatetimeIndex,
    entry_days: set[int],
    exit_days: set[int],
    stop_price: float = 97.0,
    open_override: dict[int, float] | None = None,
    low_override: dict[int, float] | None = None,
    close_override: dict[int, float] | None = None,
    sort_ret: float = 0.1,
) -> pd.DataFrame:
    rows = []
    for i, day in enumerate(sessions):
        price = 100.0
        open_px = open_override.get(i, price) if open_override else price
        low_px = (
            low_override.get(i, min(open_px, price) - 1)
            if low_override
            else min(open_px, price) - 1
        )
        close_px = close_override.get(i, price) if close_override else price
        rows.append(
            {
                "open": open_px,
                "high": max(open_px, price, close_px) + 1,
                "low": low_px,
                "close": close_px,
                "volume": 1_000_000.0,
                "entry_signal": i in entry_days,
                "exit_signal": i in exit_days,
                "stop_price": stop_price,
                "eligible": True,
                "rs_rank": 0.10,
                "ret126": 0.1,
                "rank_ret": sort_ret,
                "sort_ret": sort_ret,
                "sma20": 100.0,
            }
        )
    return pd.DataFrame(rows, index=sessions)


def patch_features(monkeypatch) -> None:
    monkeypatch.setattr(eng, "compute_features", lambda df, config: df.copy())
    monkeypatch.setattr(eng, "add_cross_sectional_rank", lambda features: None)


def test_max_positions_and_cash_constraints(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=10, freq="B")
    frames = {
        f"S{i}/USD": make_frame(sessions, entry_days={0}, exit_days=set())
        for i in range(6)
    }
    config = eng.StrategyConfig(name="test")
    result = eng.run(
        frames, config, sessions[0], sessions[-1], initial_cash=100000,
        terminal_liquidate=False,
    )
    assert len(result["final_positions"]) == 5
    buys = [o for o in result["orders"] if o["side"] == "buy"]
    assert len(buys) == 5
    # 单股不超过权益 10%，且总成交额受现金约束
    for order in buys:
        assert order["shares"] * order["price"] <= 10000 + 1


def test_cooldown_blocks_reentry(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=12, freq="B")
    frame = make_frame(sessions, entry_days={0, 2, 8}, exit_days={1})
    config = eng.StrategyConfig(name="test")
    result = eng.run(
        {frame_key: frame.copy() for frame_key in ["S0/USD"]},
        config,
        sessions[0],
        sessions[-1],
        initial_cash=100000,
        terminal_liquidate=False,
    )
    sells = [o for o in result["orders"] if o["side"] == "sell"]
    buys = [o for o in result["orders"] if o["side"] == "buy"]
    assert len(sells) == 1
    # day0 信号 -> day1 买；day1 退出信号 -> day2 卖；day2 信号被冷却拒绝；day8 信号 -> day9 买
    assert [o["session"] for o in buys] == ["2024-01-03", "2024-01-15"]


def test_stop_gap_price_matches_native_model(monkeypatch) -> None:
    """保护 95、次日 open 90、high 98：按开盘价加滑点退出，不按保护价。"""
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    frame = make_frame(
        sessions,
        entry_days={0},
        exit_days=set(),
        stop_price=95.0,
        open_override={2: 90.0},
        low_override={2: 88.0},
    )
    frame.loc[frame.index[2], "high"] = 98.0
    config = eng.StrategyConfig(name="test")
    result = eng.run(
        {"S0/USD": frame},
        config,
        sessions[0],
        sessions[-1] + pd.Timedelta(days=1),
        initial_cash=100000,
        terminal_liquidate=False,
    )
    sells = [o for o in result["orders"] if o["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["reason"] == "stop_gap"
    assert sells[0]["price"] == pytest.approx(90.0 * 0.9995)


def test_same_day_signals_follow_rank_order(monkeypatch) -> None:
    """同日六个信号按排序分数降序分配，而不是代码顺序。"""
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=6, freq="B")
    frames = {
        f"S{i}/USD": make_frame(
            sessions, entry_days={0}, exit_days=set(), sort_ret=float(i)
        )
        for i in range(6)
    }
    config = eng.StrategyConfig(name="test")
    result = eng.run(
        frames,
        config,
        sessions[0],
        sessions[-1] + pd.Timedelta(days=1),
        initial_cash=100000,
        terminal_liquidate=False,
    )
    buys = [o["symbol"] for o in result["orders"] if o["side"] == "buy"]
    assert buys == ["S5/USD", "S4/USD", "S3/USD", "S2/USD", "S1/USD"]


def test_gap_stop_uses_open(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    frame = make_frame(
        sessions,
        entry_days={0},
        exit_days=set(),
        stop_price=97.0,
        open_override={2: 90.0},
    )
    config = eng.StrategyConfig(name="test")
    result = eng.run(
        {"S0/USD": frame},
        config,
        sessions[0],
        sessions[-1],
        initial_cash=100000,
        terminal_liquidate=False,
    )
    sells = [o for o in result["orders"] if o["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["reason"] == "stop_gap"
    assert sells[0]["price"] <= 90.0


def test_entry_gap_filter_uses_prior_close(monkeypatch) -> None:
    """只改入场日收盘价，4% 开盘跳空在两个版本都必须拒绝。"""
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    buys_by_version = []
    for close in (100.0, 104.0):
        frame = make_frame(
            sessions,
            entry_days={0},
            exit_days=set(),
            open_override={1: 104.0},
            close_override={1: close},
        )
        result = eng.run(
            {"S0/USD": frame},
            eng.StrategyConfig(name="test"),
            sessions[0],
            sessions[-1] + pd.Timedelta(days=1),
            initial_cash=100000,
            terminal_liquidate=False,
        )
        buys_by_version.append([o for o in result["orders"] if o["side"] == "buy"])
    assert buys_by_version[0] == []
    assert buys_by_version[1] == []


def test_first_scoring_day_gap_uses_preheat_close(monkeypatch) -> None:
    """计分首日仍须用预热区末次收盘检查跳空，正常开盘则可成交。"""
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    for entry_open, expected_buys in ((104.0, 0), (102.0, 1)):
        frame = make_frame(
            sessions,
            entry_days={0},
            exit_days=set(),
            open_override={1: entry_open},
        )
        result = eng.run(
            {"S0/USD": frame},
            eng.StrategyConfig(name="test"),
            sessions[1],
            sessions[-1],
            terminal_liquidate=False,
        )
        buys = [order for order in result["orders"] if order["side"] == "buy"]
        assert len(buys) == expected_buys


def test_intraday_stop_does_not_release_open_capacity(monkeypatch) -> None:
    """旧仓当天日内止损不能追溯释放开盘仓位给另一标的。"""
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    for low in (98.0, 96.0):
        a = make_frame(sessions, {0}, set(), sort_ret=1.0, low_override={2: low})
        b = make_frame(sessions, {1}, set(), sort_ret=0.5)
        config = eng.StrategyConfig(
            name="test", rules=eng.PortfolioRules(max_positions=1)
        )
        result = eng.run(
            {"A/USD": a, "B/USD": b},
            config,
            sessions[0],
            sessions[-1] + pd.Timedelta(days=1),
            initial_cash=100000,
            terminal_liquidate=False,
        )
        b_buys = [o for o in result["orders"] if o["symbol"] == "B/USD" and o["side"] == "buy"]
        assert b_buys == []


def test_new_position_intraday_stop_does_not_release_open_capacity(monkeypatch) -> None:
    """新仓当天止损发生在本批开盘之后，不能释放容量继续买同批候选。"""
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    a = make_frame(sessions, {0}, set(), sort_ret=1.0, low_override={1: 96.0})
    b = make_frame(sessions, {0}, set(), sort_ret=0.5)
    config = eng.StrategyConfig(name="test", rules=eng.PortfolioRules(max_positions=1))
    result = eng.run(
        {"A/USD": a, "B/USD": b},
        config,
        sessions[0],
        sessions[-1] + pd.Timedelta(days=1),
        initial_cash=100000,
        terminal_liquidate=False,
    )
    buys = [o for o in result["orders"] if o["side"] == "buy"]
    assert [o["symbol"] for o in buys] == ["A/USD"]


def test_trend_exit_precedes_intraday_stop(monkeypatch) -> None:
    """前日趋势退出应在开盘执行，不能被当天低点改成保护价。"""
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    frame = make_frame(sessions, {0}, {1}, low_override={2: 96.0})
    result = eng.run(
        {"S0/USD": frame},
        eng.StrategyConfig(name="test"),
        sessions[0],
        sessions[-1] + pd.Timedelta(days=1),
        initial_cash=100000,
        terminal_liquidate=False,
    )
    sells = [o for o in result["orders"] if o["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["reason"] == "trend_exit"
    assert sells[0]["price"] > 99.0


def test_terminal_liquidation_uses_open_not_low(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    frame = make_frame(sessions, {0}, set(), low_override={2: 96.0})
    result = eng.run(
        {"S0/USD": frame},
        eng.StrategyConfig(name="test"),
        sessions[0],
        sessions[2] + pd.Timedelta(days=1),
        initial_cash=100000,
        terminal_liquidate=True,
    )
    sells = [o for o in result["orders"] if o["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["reason"] == "terminal"
    assert sells[0]["price"] > 99.0
