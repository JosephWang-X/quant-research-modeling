"""板块试验的时间边界、匹配筛选与开盘预算。"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import strategy_engine as eng
from str03_sector import SectorScreen, market_filters, sector_history
from str03_sector_data import SECTOR_ETF, snapshot_after


def test_sector_revision_cannot_change_prior_sessions():
    cutoff = "2024-03-31"
    later = "2024-03-27T20:00:00Z"
    usable = snapshot_after(cutoff, later)
    assert usable == "2024-04-01"
    dates = list(pd.to_datetime(["2024-03-27", "2024-03-28", "2024-04-01"]))
    maps = sector_history([{"available_on": "2024-03-01", "sectors": {"A": "XLC"}},
                           {"available_on": usable, "sectors": {"A": "XLK"}}], dates)
    assert [maps[day]["A"] for day in dates] == ["XLC", "XLC", "XLK"]


def test_market_and_sector_rank_do_not_use_future_closes():
    dates = pd.bdate_range("2023-01-01", periods=215)
    close = pd.DataFrame({s: range(100, 315) for s in ["SPY", *SECTOR_ETF.values()]}, index=dates, dtype=float)
    market, top = market_filters(close)
    assert not market.iloc[198] and market.iloc[199]
    expected = set(sorted(SECTOR_ETF.values())[:3])
    assert set(top.columns[top.iloc[199]]) == expected
    close.loc[dates[200]:] *= 100
    alt_market, alt_top = market_filters(close)
    assert market.iloc[:200].equals(alt_market.iloc[:200]) and top.iloc[:200].equals(alt_top.iloc[:200])


def test_only_treatment_requires_sector_and_leader(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=3)
    names = list("ABCDEUVWXY")
    sectors = {d: {s: "XLK" if s in "ABCDE" else "XLF" for s in names} for d in dates}
    market = pd.Series([True, False, False], index=dates)
    top = pd.DataFrame({sector: sector == "XLK" for sector in SECTOR_ETF.values()}, index=dates)
    member = pd.DataFrame(True, index=dates, columns=names)

    def signals():
        return {s: pd.DataFrame({"eligible": True, "ret126": 10-i, "entry_signal": [True, False, False]},
                                index=dates) for i, s in enumerate(names)}

    ordinary = signals()
    screened = signals()
    SectorScreen(sectors, market, top, False).filter_entries(ordinary, member)
    SectorScreen(sectors, market, top, True).filter_entries(screened, member)
    assert [s for s, f in ordinary.items() if f.loc[dates[1], "entry_prev"]] == names
    assert [s for s, f in screened.items() if f.loc[dates[1], "entry_prev"]] == ["A"]


def test_sector_budget_clips_integer_shares_and_classifies_remaining_orders(monkeypatch):
    dates = pd.bdate_range("2024-01-02", periods=4)
    names = list("ABCDE")
    frame = pd.DataFrame({"open": 100., "high": 101., "low": 99., "close": 100., "volume": 1e6,
                          "eligible": True, "ret126": 0.1, "rank_ret": 0.1, "sort_ret": 0.1,
                          "entry_signal": [True, False, False, False], "exit_signal": False,
                          "rs_rank": 0.1, "stop_price": 97.}, index=dates)
    monkeypatch.setattr(eng, "compute_features", lambda f, config: f.copy())
    monkeypatch.setattr(eng, "add_cross_sectional_rank", lambda features, member_matrix: None)
    policy = SectorScreen({d: dict.fromkeys(names, "XLK") for d in dates},
                          pd.Series(True, index=dates), pd.DataFrame(), False)
    rules = eng.PortfolioRules(risk_per_trade=0.1, max_total_risk=1, max_stock_weight=0.12)
    result = eng.run(dict.fromkeys(names, frame), eng.StrategyConfig("测试", rules=rules), dates[0], dates[-1],
                     terminal_liquidate=False, membership=dict.fromkeys(dates, set(names)), sector_screen=policy)
    assert len(result["orders"]) == 3
    assert all(row["sector_day_open_weight"] <= 0.30 for row in result["orders"])
    assert result["funnel"]["sector_capped_buys"] == 1
    assert result["funnel"]["rejected_sector_budget"] == 2
