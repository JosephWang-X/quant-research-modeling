"""E021B-1：PIT 成员表过滤与退市/停牌处理的启动级测试。

覆盖：
1. 非成员标的即使有入场信号也不得入场；
2. 停牌缺价不推断退市，公司行动在公开后按应收与现金可用时点分别入账；
3. 停牌（缺若干 session 后恢复）不得误判为退市，持仓保留；
4. 标的被移出成分表不强制退出（指数移除 ≠ 退市），仍按策略退出；
5. membership=None 时行为与改造前一致（对照）。
"""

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
    drop_sessions: set[int] | None = None,
) -> pd.DataFrame:
    rows = []
    drop = drop_sessions or set()
    for i, session in enumerate(sessions):
        if i in drop:
            continue
        rows.append(
            {
                "open": 100.0,
                "high": 101.0,
                "low": 99.0,
                "close": 100.0,
                "volume": 1_000_000.0,
                "entry_signal": i in entry_days,
                "exit_signal": i in exit_days,
                "stop_price": stop_price,
                "eligible": True,
                "rs_rank": 0.10,
                "ret126": 0.1,
                "rank_ret": 0.1,
                "sort_ret": 0.1,
                "sma20": 100.0,
            }
        )
    index = [session for i, session in enumerate(sessions) if i not in drop]
    return pd.DataFrame(rows, index=pd.DatetimeIndex(index))


def patch_features(monkeypatch) -> None:
    monkeypatch.setattr(eng, "compute_features", lambda df, config: df.copy())
    monkeypatch.setattr(eng, "add_cross_sectional_rank", lambda features, member_matrix=None: None)


def membership_over(sessions: pd.DatetimeIndex, members: set[str]) -> dict[pd.Timestamp, set[str]]:
    return {session: set(members) for session in sessions}


def test_non_member_signal_is_ignored(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=10, freq="B")
    frames = {
        "S0/USD": make_frame(sessions, entry_days={0}, exit_days=set()),
        "S1/USD": make_frame(sessions, entry_days={0}, exit_days=set()),
    }
    config = eng.StrategyConfig(name="test")
    result = eng.run(
        frames,
        config,
        sessions[0],
        sessions[-1],
        terminal_liquidate=False,
        membership=membership_over(sessions, {"S0/USD"}),
    )
    buys = [order["symbol"] for order in result["orders"] if order["side"] == "buy"]
    assert buys == ["S0/USD"]
    assert result["funnel"]["rejected_not_member"] == 1
    assert result["universe"]["membership_used"] is True


def test_missing_quotes_do_not_release_cash_based_on_future_bars(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=10, freq="B")
    delisted = make_frame(sessions[:4], entry_days={0}, exit_days=set())
    resumes = make_frame(sessions, entry_days={0}, exit_days=set(), drop_sessions={4, 5, 6})
    control = make_frame(sessions, entry_days=set(), exit_days=set())
    frames = {"DLST/USD": delisted, "CTRL/USD": control}
    config = eng.StrategyConfig(name="test")
    result = eng.run(frames, config, sessions[0], sessions[-1], terminal_liquidate=False)
    restored = eng.run({**frames, "DLST/USD": resumes}, config, sessions[0], sessions[-1], terminal_liquidate=False)
    assert result["orders"] == restored["orders"]
    assert len(result["orders"]) == 1
    assert result["daily"][:7] == restored["daily"][:7]
    assert result["final_positions"] == {"DLST/USD": result["orders"][0]["shares"]}


@pytest.mark.parametrize("available_day", [7, None])
def test_cash_action_separates_disclosure_valuation_and_available_cash(monkeypatch, available_day):
    patch_features(monkeypatch)
    dates = pd.date_range("2024-01-02", periods=9, freq="B")
    frames = {"DLST": make_frame(dates[:3], {0}, set()), "CAL": make_frame(dates, set(), set())}
    action = eng.CashAction(dates[3], dates[4], "测试来源", 11.45, dates[5],
                            dates[available_day] if available_day is not None else None)
    result = eng.run(frames, eng.StrategyConfig("分离入账"), dates[0], dates[-1],
                     corporate_actions={"DLST": action})
    rows = result["daily"]
    shares = result["orders"][0]["shares"]
    prior_cash = rows[3]["cash"]
    assert rows[3]["positions"] == {"DLST": shares}
    assert rows[4]["positions"] == {}
    assert rows[4]["receivables"]["DLST"]["value"] == shares * 100
    assert not rows[4]["receivables"]["DLST"]["amount_confirmed"]
    for row in rows[5:7]:
        assert row["cash"] == prior_cash
        assert row["nav"] == pytest.approx(prior_cash + shares * 11.45)
    assert len(result["orders"]) == 1  # 现金到账不是市场卖单
    if available_day is not None:
        assert rows[7]["cash"] == pytest.approx(prior_cash + shares * 11.45)
        assert "receivables" not in rows[7]
        assert result["metrics"]["trades"] == 1
        assert [e["status"] for e in result["funnel"]["delistings"]] == ["receivable_opened", "cash_settled"]
    else:
        assert rows[7]["cash"] == prior_cash
        assert result["unsettled_receivables"]["DLST"]["value"] == pytest.approx(shares * 11.45)
        assert result["metrics"]["trades"] == 0


def test_removal_or_stale_signal_cannot_open_position(monkeypatch):
    patch_features(monkeypatch)
    dates = pd.date_range("2024-01-02", periods=6, freq="B")
    frames = {"REM": make_frame(dates, {0}, set()),
              "SUSP": make_frame(dates, {0}, set(), drop_sessions={1}),
              "NEW": make_frame(dates, {0}, set())}
    membership = {date: {"REM", "SUSP"} if i == 0 else {"NEW", "SUSP"} for i, date in enumerate(dates)}
    result = eng.run(frames, eng.StrategyConfig("执行日成员"), dates[1], dates[-1], membership=membership)
    assert result["orders"] == []
    assert result["funnel"]["rejected_not_member"] == 2


def test_full_bar_gap_keeps_trend_exit_and_classifies_all_capacity_blocks(monkeypatch):
    patch_features(monkeypatch)
    dates = pd.date_range("2024-01-02", periods=6, freq="B")
    a = make_frame(dates, {0}, {1}, drop_sessions={2})
    a.loc[dates[3], ["open", "low"]] = [94, 93]
    frames = {"A": a, "B": make_frame(dates, {0}, set()), "C": make_frame(dates, {0}, set())}
    result = eng.run(frames, eng.StrategyConfig("组合", rules=eng.PortfolioRules(max_positions=1)),
                     dates[0], dates[-1], terminal_liquidate=False)
    assert result["daily"][2]["pending_exits"] == {"A": "trend_exit"}
    assert result["orders"][1]["reason"] == "trend_exit"
    assert result["funnel"]["rejected_capacity"] == 2
    assert result["funnel"]["candidates"] == 3


def test_suspension_gap_is_not_treated_as_delisting(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=12, freq="B")
    suspended = make_frame(sessions, entry_days={0}, exit_days={9}, drop_sessions={4, 5, 6})
    frames = {"SUSP/USD": suspended, "CTRL/USD": make_frame(sessions, entry_days=set(), exit_days=set())}
    config = eng.StrategyConfig(name="test")
    result = eng.run(frames, config, sessions[0], sessions[-1], terminal_liquidate=False)
    sells = [order for order in result["orders"] if order["side"] == "sell"]
    assert sells and sells[0]["reason"] == "trend_exit"
    assert result["funnel"]["delistings"] == []


def test_index_removal_does_not_force_exit(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=12, freq="B")
    frames = {
        "LEFT/USD": make_frame(sessions, entry_days={0}, exit_days={7}),
        "CTRL/USD": make_frame(sessions, entry_days=set(), exit_days=set()),
    }
    membership = {session: {"LEFT/USD"} if i <= 2 else set() for i, session in enumerate(sessions)}
    config = eng.StrategyConfig(name="test")
    result = eng.run(frames, config, sessions[0], sessions[-1], membership=membership)
    sells = [order for order in result["orders"] if order["side"] == "sell"]
    assert sells and sells[0]["reason"] == "trend_exit"
    assert result["funnel"]["delistings"] == []


def test_membership_none_keeps_previous_behavior(monkeypatch) -> None:
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=10, freq="B")
    frames = {
        "S0/USD": make_frame(sessions, entry_days={0}, exit_days=set()),
        "S1/USD": make_frame(sessions, entry_days={0}, exit_days=set()),
    }
    config = eng.StrategyConfig(name="test")
    result = eng.run(frames, config, sessions[0], sessions[-1], terminal_liquidate=False)
    buys = [order["symbol"] for order in result["orders"] if order["side"] == "buy"]
    assert sorted(buys) == ["S0/USD", "S1/USD"]
    assert result["universe"]["membership_used"] is False
