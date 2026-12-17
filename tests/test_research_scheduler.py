"""X4 隔离研究路径的契约测试。

覆盖：不支持模式显式报错、辅助引擎挂起退出/终端缺价、原生调度器与引擎同例。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "user_data" / "strategies"))

import strategy_engine as eng  # noqa: E402
from freqtrade.enums import TradingMode  # noqa: E402
from freqtrade.exceptions import OperationalException  # noqa: E402
from freqtrade.optimize.backtesting import Backtesting  # noqa: E402
from ParityProbes import P03TrendExitProbe  # noqa: E402


@pytest.fixture(autouse=True)
def isolated_run_root():
    """每个测试使用唯一运行目录，禁止触碰第五轮正式归档。"""
    import round5_parity as r

    return r.set_run_root(label="cc_e021a_round6/test_runs")


def make_backtesting():
    inst = object.__new__(Backtesting)
    inst._exchange_name = "alpacastocks"
    inst.timeframe = "1d"
    inst.timeframe_detail = None
    inst.trading_mode = TradingMode.SPOT
    inst._can_short = False
    inst.dynamic_pairlist = False
    inst._position_stacking = False
    strategy = object.__new__(P03TrendExitProbe)
    strategy.order_types = {
        "entry": "market",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    strategy.use_exit_signal = True
    strategy.position_adjustment_enable = False
    strategy.trailing_stop = False
    strategy.use_custom_roi = False
    inst.strategy = strategy
    return inst, strategy


def test_valid_research_scheduler_config_accepted():
    inst, _ = make_backtesting()
    inst._validate_research_scheduler()


@pytest.mark.parametrize(
    ("attr", "value", "needle"),
    [
        ("_exchange_name", "binance", "exchange=binance"),
        ("timeframe", "1h", "timeframe=1h"),
        ("timeframe_detail", "1m", "timeframe_detail=1m"),
        ("trading_mode", TradingMode.FUTURES, "trading_mode="),
        ("_can_short", True, "can_short"),
        ("dynamic_pairlist", True, "dynamic_pairlist"),
        ("_position_stacking", True, "position_stacking"),
        ("_stoploss", -0.01, "stoploss="),
    ],
)
def test_unsupported_mode_is_rejected(attr, value, needle):
    inst, strategy = make_backtesting()
    if attr == "_stoploss":
        strategy.stoploss = value
    else:
        setattr(inst, attr, value)
    with pytest.raises(OperationalException) as exc:
        inst._validate_research_scheduler()
    assert needle in str(exc.value)


@pytest.mark.parametrize(
    ("attr", "value", "needle"),
    [
        ("order_types", {"entry": "limit", "exit": "market", "stoploss": "market"}, "order_types.entry"),
        ("position_adjustment_enable", True, "position_adjustment_enable"),
        ("trailing_stop", True, "trailing_stop"),
        ("use_custom_roi", True, "use_custom_roi"),
        ("minimal_roi", {"0": 0.1}, "minimal_roi"),
    ],
)
def test_unsupported_strategy_rule_is_rejected(attr, value, needle):
    inst, strategy = make_backtesting()
    setattr(strategy, attr, value)
    with pytest.raises(OperationalException) as exc:
        inst._validate_research_scheduler()
    assert needle in str(exc.value)


def make_frame(sessions, entry_days, exit_days, stop_price=97.0):
    rows = []
    for i, session in enumerate(sessions):
        rows.append(
            {
                "open": 100.0,
                "high": 101.0,
                "low": 98.0,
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
    return pd.DataFrame(rows, index=sessions)


def patch_features(monkeypatch):
    monkeypatch.setattr(eng, "compute_features", lambda df, config: df.copy())
    monkeypatch.setattr(eng, "add_cross_sectional_rank", lambda features: None)


def test_pending_exit_survives_missing_quote_and_blocks_reentry(monkeypatch):
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=5, freq="B")
    frame = make_frame(sessions, entry_days={0, 2}, exit_days={1})
    frame.loc[frame.index[2], "open"] = float("nan")
    result = eng.run(
        {"A/USD": frame},
        eng.StrategyConfig(name="test"),
        sessions[0],
        sessions[-1] + pd.Timedelta(days=1),
        initial_cash=100000,
        terminal_liquidate=False,
    )
    buys = [o for o in result["orders"] if o["side"] == "buy"]
    sells = [o for o in result["orders"] if o["side"] == "sell"]
    assert [o["session"] for o in buys] == ["2024-01-03"]
    assert len(sells) == 1
    assert sells[0]["session"] == "2024-01-05"
    assert sells[0]["reason"] == "trend_exit"
    assert result["final_positions"] == {}


def test_terminal_missing_quote_is_not_faked(monkeypatch):
    patch_features(monkeypatch)
    sessions = pd.date_range("2024-01-02", periods=4, freq="B")
    frame_a = make_frame(sessions, entry_days={0}, exit_days=set())
    frame_a = frame_a.loc[sessions[:3]]  # A 的数据止于 01-04
    frame_b = make_frame(sessions, entry_days=set(), exit_days=set())
    result = eng.run(
        {"A/USD": frame_a, "B/USD": frame_b},
        eng.StrategyConfig(name="test"),
        sessions[0],
        sessions[-1] + pd.Timedelta(days=1),
        initial_cash=100000,
        terminal_liquidate=True,
    )
    assert result["final_positions"] == {"A/USD": pytest.approx(result["uncleared"]["A/USD"]["shares"])}
    assert result["uncleared"]["A/USD"]["reason"] == "terminal_no_quote"
    assert result["uncleared"]["A/USD"]["last_price"] == pytest.approx(100.0)
    assert not [o for o in result["orders"] if o["side"] == "sell" and o["symbol"] == "A/USD"]
    # 未清算持仓按最近有效收盘计入净值，而不是现金余额。
    assert result["daily"][-1]["nav"] == pytest.approx(99991.9)


def test_native_scheduler_p03_matches_engine():
    import round5_parity as r

    case = next(c for c in r.build_cases() if c["name"] == "p03_trend")
    data_dir = r.write_case_data(case)
    config = r.write_config(case, data_dir)
    native = r.run_native(case, data_dir, config)
    engine = r.run_engine(case, data_dir)
    native_orders = r.native_orders(native)
    engine_orders = r.engine_orders(engine["orders"])
    assert r.orders_equivalent(native_orders, engine_orders)
    sells = [o for o in native_orders if o["side"] == "sell"]
    assert len(sells) == 1
    assert sells[0]["reason"] == "trend_exit"
    assert sells[0]["price"] == pytest.approx(99.95)


def test_native_scheduler_p06_capacity_blocks_same_batch_entry():
    import round5_parity as r

    case = next(c for c in r.build_cases() if c["name"] == "p06_capacity_ab")
    data_dir = r.write_case_data(case)
    config = r.write_config(case, data_dir)
    native = r.run_native(case, data_dir, config)
    engine = r.run_engine(case, data_dir)
    native_orders = r.native_orders(native)
    assert not [o for o in native_orders if o["symbol"] == "B/USD"]
    assert [o["reason"] for o in native_orders if o["side"] == "sell"] == ["stop_intraday"]
    assert engine["funnel"]["rejected_capacity"] == 1
    assert r.orders_equivalent(native_orders, r.engine_orders(engine["orders"]))


def test_cli_rejects_unsupported_scheduler_mode():
    import json

    import round5_parity as r

    case = next(c for c in r.build_cases() if c["name"] == "p03_trend").copy()
    case["name"] = "unsupported_p03_trend_test"
    data_dir = r.write_case_data(case)
    config = r.write_config(case, data_dir)
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["order_types"] = {
        "entry": "limit",
        "exit": "market",
        "stoploss": "market",
        "stoploss_on_exchange": False,
    }
    config.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with pytest.raises(RuntimeError) as exc:
        r.run_native(case, data_dir, config)
    assert "research_session_scheduler 不支持" in str(exc.value)


def test_native_cash_boundary_buys_max_affordable_shares(isolated_run_root):
    """完整原生费用临界：A 占用后 B 只买 80 股，现金差由实际费用解释。"""
    import round5_parity as r

    case = next(c for c in r.build_cases() if c["name"] == "p02_cash_boundary")
    data_dir = r.write_case_data(case)
    config = r.write_config(case, data_dir)
    native = r.run_native(case, data_dir, config)
    engine = r.run_engine(case, data_dir)

    entries = [entry for session in native["sessions"] for entry in session["entries"]]
    b_entries = [entry for entry in entries if entry["pair"] == "B/USD"]
    assert len(b_entries) == 1
    assert b_entries[0]["amount"] == 80
    assert b_entries[0]["stake"] == pytest.approx(8004.0)
    # 实际框架费用字段：stake × fee_open，四舍五入到分。
    assert round(b_entries[0]["stake"] * b_entries[0]["fee_open"], 2) == pytest.approx(4.00)

    session = next(s for s in native["sessions"] if s["session"] == "2024-01-05")
    assert session["cash_after"] == pytest.approx(100.09, abs=0.01)

    native_orders = r.native_orders(native)
    engine_orders = r.engine_orders(engine["orders"])
    assert r.orders_equivalent(native_orders, engine_orders)
    b_buy = [o for o in native_orders if o["side"] == "buy" and o["symbol"] == "B/USD"][0]
    assert b_buy["shares"] == 80
    # 路径必须落在本次唯一运行目录内，不能指向第五轮归档。
    assert isolated_run_root in Path(native["zip"]).resolve().parents
    assert isolated_run_root in Path(native["session_log_path"]).resolve().parents


def test_default_path_p06_still_allows_same_batch_entry():
    """关闭调度器时保留原路径行为，作为 X4 修复前的对照。"""
    import json

    import round5_parity as r

    case = next(c for c in r.build_cases() if c["name"] == "p06_capacity_ab").copy()
    case["name"] = "old_p06_capacity_ab_test"
    data_dir = r.write_case_data(case)
    config = r.write_config(case, data_dir)
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["research_session_scheduler"] = False
    payload.pop("research_session_log", None)
    config.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    native = r.run_native(case, data_dir, config)
    b_trades = [t for t in native["trades"] if t["pair"] == "B/USD"]
    assert len(b_trades) == 1
    assert str(b_trades[0]["open_date"]).startswith("2024-01-05")
