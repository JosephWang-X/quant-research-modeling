"""STR-01 原生接线的局部契约回归，不代表平台对账已经通过。"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from freqtrade.optimize.backtesting import research_entry_amounts
from freqtrade.persistence import Trade

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "user_data" / "strategies"))
from Str01Breakout import Str01Breakout  # noqa: E402


def make_strategy(stop: float = 97.0, wallet: float = 100000.0) -> Str01Breakout:
    strategy = object.__new__(Str01Breakout)
    strategy.config = {
        "research_fee_pct": 0.0005,
        "research_fee_min": 0.20,
        "research_slippage_bps": 5.0,
    }
    strategy.wallets = SimpleNamespace(
        get_total_stake_amount=lambda: wallet,
        get_available_stake_amount=lambda: wallet,
        get_free=lambda currency: wallet,
    )
    strategy._signal_stop = lambda pair, current_time: stop
    return strategy


def signal_row(prev_close: float, stop: float) -> pd.Series:
    return pd.Series({"close": prev_close, "stop_price": stop})


@pytest.fixture(autouse=True)
def no_trades(monkeypatch):
    monkeypatch.setattr(Trade, "get_trades_proxy", staticmethod(lambda **kwargs: []))
    monkeypatch.setattr(Trade, "get_open_trades", staticmethod(lambda: []))


def confirm(strategy: Str01Breakout, prev_close: float, open_ref: float, stop: float) -> bool:
    strategy._signal_row = lambda pair, current_time: signal_row(prev_close, stop)
    strategy._signal_stop = lambda pair, current_time: stop
    return strategy.confirm_trade_entry(
        pair="S0/USD",
        order_type="market",
        amount=1.0,
        rate=open_ref * 1.0005,
        time_in_force="GTC",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        entry_tag=None,
        side="long",
    )


@pytest.mark.parametrize("min_stake, expected_zero", [(20000.0, True), (1.0, False)])
def test_minimum_stake_never_raises_risk_sized_order(min_stake, expected_zero):
    strategy = make_strategy()
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=100.0,
        proposed_stake=10000.0,
        min_stake=min_stake,
        max_stake=50000.0,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    if expected_zero:
        assert stake == 0.0
    else:
        assert stake > 0


def test_cash_boundary_reduces_to_affordable_integer_shares():
    """主审反例：81 股预算不足，但 80 股含费可执行，不能整单拒绝。"""
    strategy = make_strategy(wallet=100000.0)
    strategy._session_equity = lambda current_time: 100000.0
    strategy.wallets = SimpleNamespace(
        get_total_stake_amount=lambda: 100000.0,
        get_available_stake_amount=lambda: 8106.10,
        get_free=lambda currency: 8106.10,
    )
    strategy._signal_stop = lambda pair, current_time: 97.0
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=100.0,
        proposed_stake=20000.0,
        min_stake=1.0,
        max_stake=8106.10,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    assert stake > 0
    amount, notional, fee = research_entry_amounts(stake, 100.05, 0.0005, 0.20, 1.0)
    assert amount == 80
    assert notional == pytest.approx(8004.0)
    assert fee == pytest.approx(4.00)
    assert notional + fee <= 8106.10 + 1e-9
    assert stake <= 8106.10 + 1e-9


def test_cash_boundary_never_raises_share_count():
    """缩减只能向下；80 股边界不得被费用重算抬回 81 股。"""
    strategy = make_strategy(wallet=100000.0)
    strategy._session_equity = lambda current_time: 100000.0
    strategy.wallets = SimpleNamespace(
        get_total_stake_amount=lambda: 100000.0,
        get_available_stake_amount=lambda: 8008.02,
        get_free=lambda currency: 8008.02,
    )
    strategy._signal_stop = lambda pair, current_time: 97.0
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=100.0,
        proposed_stake=20000.0,
        min_stake=1.0,
        max_stake=8008.02,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    amount, notional, fee = research_entry_amounts(stake, 100.05, 0.0005, 0.20, 1.0)
    assert amount == 80
    assert notional + fee <= 8008.02 + 1e-9


def test_cash_short_of_fee_is_rejected():
    strategy = make_strategy(wallet=100.0)
    strategy._session_equity = lambda current_time: 100.0
    strategy.wallets = SimpleNamespace(
        get_total_stake_amount=lambda: 100.0,
        get_available_stake_amount=lambda: 100.0,
        get_free=lambda currency: 100.0,
    )
    strategy._signal_stop = lambda pair, current_time: 97.0
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=100.0,
        proposed_stake=101.0,
        min_stake=1.0,
        max_stake=100.0,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    assert stake == 0.0


def test_minimum_fee_is_charged_on_small_notional():
    strategy = make_strategy(wallet=1000.0)
    strategy._session_equity = lambda current_time: 1000.0
    strategy.wallets = SimpleNamespace(
        get_total_stake_amount=lambda: 1000.0,
        get_available_stake_amount=lambda: 1000.0,
        get_free=lambda currency: 1000.0,
    )
    strategy._signal_stop = lambda pair, current_time: 9.9
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=10.0,
        proposed_stake=1000.0,
        min_stake=1.0,
        max_stake=1000.0,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    assert stake > 0
    amount, notional, fee = research_entry_amounts(stake, 10.005, 0.0005, 0.20, 1.0)
    assert amount >= 1
    assert fee == pytest.approx(0.20)
    assert notional + fee <= stake + 1e-9


def test_less_than_one_share_is_rejected():
    strategy = make_strategy(wallet=100.0)
    strategy._session_equity = lambda current_time: 100.0
    strategy.wallets = SimpleNamespace(
        get_total_stake_amount=lambda: 100.0,
        get_available_stake_amount=lambda: 100.0,
        get_free=lambda currency: 100.0,
    )
    strategy._signal_stop = lambda pair, current_time: 97.0
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=100.0,
        proposed_stake=50.0,
        min_stake=1.0,
        max_stake=100.0,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    assert stake == 0.0


def test_stock_weight_cap_includes_fee_budget():
    """单股 10% 上限按含费预算执行，不能因费用多买一股。"""
    wallet = 100161.204875
    strategy = make_strategy(wallet=wallet)
    strategy.risk_per_trade = 1.0
    strategy._session_equity = lambda current_time: wallet
    strategy.wallets = SimpleNamespace(
        get_total_stake_amount=lambda: wallet,
        get_available_stake_amount=lambda: wallet,
        get_free=lambda currency: wallet,
    )
    strategy._signal_stop = lambda pair, current_time: 160.0
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=166.81,
        proposed_stake=20032.0,
        min_stake=1.0,
        max_stake=wallet,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    assert stake > 0
    amount, notional, fee = research_entry_amounts(stake, 166.893405, 0.0005, 0.20, 1.0)
    assert amount == 59
    assert notional + fee <= wallet * 0.10 + 1e-9


def test_budget_produces_target_integer_shares():
    strategy = make_strategy()
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=100.0,
        proposed_stake=20000.0,
        min_stake=1.0,
        max_stake=100000.0,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    assert stake > 0
    amount, notional, fee = research_entry_amounts(
        stake, 100.0 * 1.0005, 0.0005, 0.20, 1.0
    )
    # 风险股数 = floor(100000×0.25% / (100.05-97)) = 81
    assert amount == 81
    assert notional + fee <= stake + 1e-9


def test_gap_boundary_uses_raw_open():
    strategy = make_strategy()
    # 前收 100，原始开盘 103，恰好 3%：允许；滑点后的 rate 不应参与判断
    assert confirm(strategy, 100.0, 103.0, 97.0) is True
    assert confirm(strategy, 100.0, 103.01, 97.0) is False


def test_stop_distance_boundary_uses_raw_open():
    strategy = make_strategy()
    # 原始开盘 100，保护 92：距离恰好 8%，允许；91.99 为 8.01%，拒绝
    assert confirm(strategy, 100.0, 100.0, 92.0) is True
    assert confirm(strategy, 100.0, 100.0, 91.99) is False


def test_equity_snapshot_uses_previous_close(monkeypatch):
    """组合预算使用信号日收盘权益，并在同一 session 内冻结。"""
    strategy = make_strategy()
    strategy.config["stake_currency"] = "USD"
    strategy.wallets = SimpleNamespace(
        get_free=lambda currency: 40000.0,
        get_total_stake_amount=lambda: 100000.0,
        get_available_stake_amount=lambda: 100000.0,
    )
    trade = SimpleNamespace(pair="A/USD", amount=100.0, stake_amount=20000.0)
    monkeypatch.setattr(Trade, "get_open_trades", staticmethod(lambda: [trade]))
    strategy._signal_row = lambda pair, current_time: pd.Series(
        {"close": 200.0, "stop_price": 97.0}
    )
    moment = datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc)
    assert strategy._session_equity(moment) == pytest.approx(60000.0)
    # 同一 session 冻结：现金变化不影响已计算的权益
    strategy.wallets = SimpleNamespace(
        get_free=lambda currency: 0.0,
        get_total_stake_amount=lambda: 100000.0,
        get_available_stake_amount=lambda: 100000.0,
    )
    assert strategy._session_equity(moment) == pytest.approx(60000.0)

    strategy._signal_stop = lambda pair, current_time: 97.0
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=moment,
        current_rate=100.0,
        proposed_stake=20000.0,
        min_stake=1.0,
        max_stake=100000.0,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    amount, _, _ = research_entry_amounts(stake, 100.0 * 1.0005, 0.0005, 0.20, 1.0)
    # 60000 × 0.25% / (100.05-97) = 49.18 -> 49
    assert amount == 49


def test_cooldown_requires_five_full_sessions(monkeypatch):
    """同股退出后必须满 5 个完整 session，最早第 6 个 session 再入场。"""
    strategy = make_strategy()
    strategy._signal_row = lambda pair, current_time: pd.Series(
        {"close": 100.0, "stop_price": 97.0}
    )
    closed_trade = SimpleNamespace(
        close_date_utc=datetime(2024, 1, 5, 14, 30, tzinfo=timezone.utc)
    )
    monkeypatch.setattr(
        Trade, "get_trades_proxy", staticmethod(lambda **kwargs: [closed_trade])
    )

    def at(moment):
        return strategy.confirm_trade_entry(
            pair="S0/USD",
            order_type="market",
            amount=1.0,
            rate=100.0 * 1.0005,
            time_in_force="GTC",
            current_time=moment,
            entry_tag=None,
            side="long",
        )

    # 1-05 退出，1-12 只有 5 个 session（1-08..1-12），拒绝
    assert at(datetime(2024, 1, 12, 14, 30, tzinfo=timezone.utc)) is False
    # 1-16 为第 6 个 session（1-15 为 MLK 假日），允许
    assert at(datetime(2024, 1, 16, 14, 30, tzinfo=timezone.utc)) is True


def test_budget_never_exceeds_cash_or_cap():
    strategy = make_strategy(wallet=1000.0)
    stake = strategy.custom_stake_amount(
        pair="S0/USD",
        current_time=datetime(2024, 1, 3, 14, 30, tzinfo=timezone.utc),
        current_rate=100.0,
        proposed_stake=500.0,
        min_stake=1.0,
        max_stake=500.0,
        leverage=1.0,
        entry_tag="test",
        side="long",
    )
    assert 0.0 <= stake <= 500.0
