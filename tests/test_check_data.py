"""check_data.py 的离线合成测试。

这些测试不依赖真实行情，覆盖执行计划书 Task 6 要求的空输入、
重复、缺口、OHLC 矛盾、日历边界与异常波动分支。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_data  # noqa: E402


START = "2024-01-02"
END = "2024-02-01"


def nyse_sessions(start: str, end: str) -> list[pd.Timestamp]:
    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(start_date=start, end_date=end)
    index = pd.DatetimeIndex(schedule.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    return [pd.Timestamp(d) for d in sorted(set(index.date))]


def make_bars(sessions: list[pd.Timestamp]) -> pd.DataFrame:
    """生成价格平稳、每日一根的合法日线。"""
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


def write_case(tmp_path: Path, frame: pd.DataFrame, symbol: str = "AAPL/USD") -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(exist_ok=True)
    frame.to_feather(data_dir / f"{check_data.pair_to_filename(symbol)}-1d.feather")
    config = tmp_path / "stocks.json"
    config.write_text(
        json.dumps({"exchange": {"pair_whitelist": [symbol]}}), encoding="utf-8"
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
        START,
        "--end",
        END,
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


def load_report(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "reports" / "check.json").read_text(encoding="utf-8"))


def test_missing_directory_exits_2(tmp_path: Path) -> None:
    config = tmp_path / "stocks.json"
    config.write_text(json.dumps({"exchange": {"pair_whitelist": ["AAPL/USD"]}}))
    assert run_check(tmp_path, tmp_path / "nope", config) == 2


def test_missing_file_exits_1(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    config = tmp_path / "stocks.json"
    config.write_text(json.dumps({"exchange": {"pair_whitelist": ["AAPL/USD"]}}))
    assert run_check(tmp_path, data_dir, config) == 1


def test_empty_file_fails(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "AAPL_USD-1d.feather").write_bytes(b"")
    config = tmp_path / "stocks.json"
    config.write_text(json.dumps({"exchange": {"pair_whitelist": ["AAPL/USD"]}}))
    assert run_check(tmp_path, data_dir, config) == 1
    result = load_report(tmp_path)["results"][0]
    assert "文件为空" in result["errors"]


def test_clean_data_passes(tmp_path: Path) -> None:
    frame = make_bars(nyse_sessions(START, END))
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config) == 0
    result = load_report(tmp_path)["results"][0]
    assert result["errors"] == []
    assert result["rows"] == len(frame)


def test_duplicate_timestamp_fails(tmp_path: Path) -> None:
    frame = make_bars(nyse_sessions(START, END))
    frame = pd.concat([frame, frame.iloc[[5]]], ignore_index=True)
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config) == 1
    result = load_report(tmp_path)["results"][0]
    assert result["duplicate_timestamps"] == 1


def test_same_session_two_timestamps_fails(tmp_path: Path) -> None:
    frame = make_bars(nyse_sessions(START, END))
    extra = frame.iloc[[5]].copy()
    # 同一纽约 session 的另一个 UTC 时刻，时间戳不同但 session 相同
    extra["date"] = extra["date"] + pd.Timedelta(hours=8)
    frame = pd.concat([frame, extra], ignore_index=True)
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config) == 1
    result = load_report(tmp_path)["results"][0]
    assert result["duplicate_sessions"]


def test_ohlc_error_fails(tmp_path: Path) -> None:
    frame = make_bars(nyse_sessions(START, END))
    frame.loc[3, "high"] = frame.loc[3, "close"] - 1
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config) == 1
    assert load_report(tmp_path)["results"][0]["ohlc_errors"] == 1


def test_missing_session_fails_then_allowlist_passes(tmp_path: Path) -> None:
    sessions = nyse_sessions(START, END)
    missing = sessions[10]
    frame = make_bars([s for s in sessions if s != missing])
    data_dir, config = write_case(tmp_path, frame)

    assert run_check(tmp_path, data_dir, config) == 1
    report = load_report(tmp_path)["results"][0]
    assert str(missing.date()) in report["missing_sessions"]

    allow = tmp_path / "allow.csv"
    allow.write_text(f"symbol,session\nAAPL/USD,{missing.date()}\n", encoding="utf-8")
    assert run_check(tmp_path, data_dir, config, "--allow-missing", str(allow)) == 0
    report = load_report(tmp_path)["results"][0]
    assert str(missing.date()) in report["explicit_missing"]
    assert report["errors"] == []


def test_weekend_bar_fails(tmp_path: Path) -> None:
    frame = make_bars(nyse_sessions(START, END))
    saturday = pd.Timestamp("2024-01-06")
    row = {
        "date": saturday.tz_localize("America/New_York").tz_convert("UTC"),
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.0,
        "volume": 0.0,
    }
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config) == 1
    result = load_report(tmp_path)["results"][0]
    assert "2024-01-06" in result["unexpected_sessions"]


def test_preheating_data_not_reported_as_unexpected(tmp_path: Path) -> None:
    # 计分区间之前的数据属于预热，不应被当作范围外异常
    sessions = nyse_sessions("2023-12-01", END)
    frame = make_bars(sessions)
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config) == 0
    result = load_report(tmp_path)["results"][0]
    assert result["unexpected_sessions"] == []


def test_abnormal_return_is_warning_not_failure(tmp_path: Path) -> None:
    frame = make_bars(nyse_sessions(START, END))
    frame.loc[5, ["open", "high", "low", "close"]] *= 1.6
    frame.loc[6:, ["open", "high", "low", "close"]] *= 1.6
    data_dir, config = write_case(tmp_path, frame)
    assert run_check(tmp_path, data_dir, config) == 0
    result = load_report(tmp_path)["results"][0]
    assert result["abnormal_returns"]
    assert result["errors"] == []
