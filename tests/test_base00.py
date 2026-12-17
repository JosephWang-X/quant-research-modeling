"""BASE-00 买入持有基准的合成测试。"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import base00_buyhold as base00  # noqa: E402


def make_frame() -> pd.DataFrame:
    dates = pd.date_range("2024-01-02", periods=5, freq="B")
    return pd.DataFrame(
        {
            "date": dates.tz_localize("America/New_York").tz_convert("UTC"),
            "session_date": dates,
            "open": [100.0, 100.5, 101.0, 102.0, 103.0],
            "high": [101.0, 101.5, 102.0, 103.0, 104.0],
            "low": [99.0, 99.5, 100.0, 101.0, 102.0],
            "close": [100.2, 100.8, 101.5, 102.5, 104.0],
            "volume": [1e6] * 5,
        }
    )


def test_hand_calculated_round_trip() -> None:
    nav, metrics = base00.run(make_frame(), 100000, 0.0005, 0.20, 0.0)
    entry = base00.compute_entry_cost(100000, 100.0, 0.0005, 0.20)
    shares = entry["shares"]
    exit_value = shares * 103.0
    exit_fee = base00.round_cent(max(0.20, exit_value * 0.0005))
    expected = exit_value - exit_fee

    assert metrics["shares"] == pytest.approx(shares)
    assert metrics["entry_fee"] == pytest.approx(entry["fee"])
    assert metrics["entry_fee"] == pytest.approx(49.98)
    assert metrics["final_cash"] == pytest.approx(expected)
    assert metrics["total_return"] == pytest.approx(expected / 100000 - 1)
    assert nav.iloc[0] == pytest.approx(shares * 100.2)
    assert nav.iloc[-1] == pytest.approx(expected)


def test_slippage_reduces_result() -> None:
    _, no_slip = base00.run(make_frame(), 100000, 0.0005, 0.20, 0.0)
    _, with_slip = base00.run(make_frame(), 100000, 0.0005, 0.20, 5.0)
    assert with_slip["final_cash"] < no_slip["final_cash"]


def test_minimum_fee_applies_for_small_account() -> None:
    _, metrics = base00.run(make_frame(), 100.0, 0.0005, 0.20, 0.0)
    # 100 美元 × 0.05% = 0.05，低于最低 0.20
    assert metrics["entry_fee"] == pytest.approx(0.20)
    assert math.isfinite(metrics["final_cash"])


def test_annualized_uses_calendar_days_and_exposure() -> None:
    _, metrics = base00.run(make_frame(), 100000, 0.0005, 0.20, 0.0)
    assert metrics["calendar_days"] > 0
    assert metrics["trading_days_held"] == 5
    assert metrics["exposure"] == pytest.approx(1.0)


def test_insufficient_sessions_raises() -> None:
    frame = make_frame().iloc[:2]
    with pytest.raises(SystemExit):
        base00.run(frame, 100000, 0.0005, 0.20, 0.0)


def test_load_sessions_trims_half_open_range(tmp_path: Path) -> None:
    frame = make_frame()
    path = tmp_path / "SPY_USD-1d.feather"
    frame.drop(columns=["session_date"]).to_feather(path)

    loaded = base00.load_sessions(
        path, pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-05")
    )
    # 半开区间：[01-03, 01-05) 只保留 01-03 与 01-04
    assert len(loaded) == 2
    assert str(loaded.iloc[0]["session_date"].date()) == "2024-01-03"
    assert str(loaded.iloc[-1]["session_date"].date()) == "2024-01-04"
