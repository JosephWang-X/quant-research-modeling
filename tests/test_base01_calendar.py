"""BASE-01 周末日历标记测试：跨年周、假日缺周五、数据末行与截断不变性。"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "base01_etf_trend", ROOT / "user_data" / "strategies" / "Base01EtfTrend.py"
)
base01 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(base01)


def sessions(start: str, end: str) -> pd.DatetimeIndex:
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(start_date=start, end_date=end)
    index = pd.DatetimeIndex(schedule.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    return pd.DatetimeIndex(sorted(set(index.date)))


def test_cross_year_week_end() -> None:
    s = sessions("2023-12-20", "2024-01-05")
    ends = base01.week_end_sessions(s)
    # 2023-12-25 休市，该周最后 session 是 12-29
    assert pd.Timestamp("2023-12-29") in ends
    assert pd.Timestamp("2024-01-05") in ends
    assert pd.Timestamp("2024-01-01") not in ends  # 元旦休市


def test_holiday_friday_absent() -> None:
    # 2024-01-15 是 MLK 假日，该周最后 session 是 01-12 周五
    s = sessions("2024-01-08", "2024-01-19")
    ends = base01.week_end_sessions(s)
    assert pd.Timestamp("2024-01-12") in ends
    assert pd.Timestamp("2024-01-19") in ends
    assert pd.Timestamp("2024-01-15") not in ends


def test_good_friday_absent() -> None:
    # 2024-03-29 Good Friday 休市，该周最后 session 是 03-28 周四
    s = sessions("2024-03-25", "2024-04-05")
    ends = base01.week_end_sessions(s)
    assert pd.Timestamp("2024-03-28") in ends
    assert pd.Timestamp("2024-03-29") not in ends
    assert pd.Timestamp("2024-04-05") in ends


def test_truncated_data_does_not_change_existing_flags() -> None:
    full = sessions("2024-01-02", "2024-01-26")
    truncated = sessions("2024-01-02", "2024-01-10")
    full_ends = base01.week_end_sessions(full)
    truncated_ends = base01.week_end_sessions(truncated)
    # 截断只影响截断之后的周，已有日期不得改变
    for day in truncated:
        assert (day in full_ends) == (day in truncated_ends)


def test_data_ends_midweek_not_marked() -> None:
    s = sessions("2024-01-02", "2024-01-10")  # 结束于周三
    ends = base01.week_end_sessions(s)
    assert pd.Timestamp("2024-01-10") not in ends
    assert pd.Timestamp("2024-01-05") in ends
