"""生成执行层测试用的合成日线。

场景：
- hold:    平滑上涨，用于最小持有回测与期末强平
- gap_a:   保护价 95、次日 open 90 / high 92 / low 88
- gap_b:   保护价 95、次日 open 90 / high 98 / low 88
- weekend: 在正常序列中加入周六 K 线，验证回测是否加载非交易日

用法：
    python scripts/make_synthetic_data.py --scenario gap_b \
        --out-dir user_data/data/synthetic_gap_b
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal


def session_dates(start: str, end: str) -> list[pd.Timestamp]:
    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(start_date=start, end_date=end)
    index = pd.DatetimeIndex(schedule.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    return [pd.Timestamp(d) for d in sorted(set(index.date))]


def bar(session: pd.Timestamp, o: float, h: float, l: float, c: float, v: float = 1_000_000.0) -> dict:
    return {
        "date": session.tz_localize("America/New_York").tz_convert("UTC"),
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "volume": v,
    }


def build(scenario: str) -> pd.DataFrame:
    sessions = session_dates("2024-01-02", "2024-01-12")
    rows: list[dict] = []
    if scenario == "flat":
        # 第二根 K 线开高低收相同，滑点后的市价买单会超出历史区间
        rows.append(bar(sessions[0], 100.01, 101.01, 99.01, 100.01))
        rows.append(bar(sessions[1], 100.01, 100.01, 100.01, 100.01))
        for i, s in enumerate(sessions[2:], start=2):
            price = 100.01 + 0.5 * i
            rows.append(bar(s, price, price + 1, price - 1, price))
        return pd.DataFrame(rows)

    if scenario == "trend_300":
        # 300 个交易日：先上涨后下跌，用于趋势基准的进出场测试
        sessions = session_dates("2023-01-03", "2024-12-31")[:300]
        price = 100.0
        for i, s in enumerate(sessions):
            price *= 1.001 if i < 220 else 0.998
            price = round(price, 2)
            rows.append(bar(s, price, round(price * 1.005, 2), round(price * 0.995, 2), price))
        return pd.DataFrame(rows)

    if scenario == "gap_entry_warm":
        # 约 250 根预热 + 信号日 + 4% 跳空，用于验证预热不改变回调可见范围
        sessions = session_dates("2023-01-03", "2024-01-12")
        signal = pd.Timestamp("2024-01-02")
        for s in sessions:
            if s <= signal:
                rows.append(bar(s, 100.01, 101.01, 99.01, 100.01))
            else:
                rows.append(bar(s, 104.01, 105.01, 103.01, 104.01))
        return pd.DataFrame(rows)

    if scenario == "gap_entry":
        # 次日开盘相对信号收盘跳空 4%，用于验证入场确认拒绝逻辑
        rows.append(bar(sessions[0], 100.01, 101.01, 99.01, 100.01))
        rows.append(bar(sessions[1], 104.01, 105.01, 103.01, 104.01))
        for i, s in enumerate(sessions[2:], start=2):
            rows.append(bar(s, 104.01, 105.01, 103.01, 104.01 + 0.1 * i))
        return pd.DataFrame(rows)

    if scenario in {"gap_a", "gap_b"}:
        high_1_04 = 92.01 if scenario == "gap_a" else 98.01
        rows.append(bar(sessions[0], 100.01, 101.01, 99.01, 100.01))
        rows.append(bar(sessions[1], 100.01, 101.01, 99.01, 100.01))
        rows.append(bar(sessions[2], 90.01, high_1_04, 88.01, 91.01))
        for i, s in enumerate(sessions[3:], start=3):
            rows.append(bar(s, 91.01, 92.01, 90.01, 91.01 + 0.1 * i))
        return pd.DataFrame(rows)

    price = 100.01
    for s in sessions:
        rows.append(bar(s, price, price + 1, price - 1, price))
        price += 0.5

    if scenario == "weekend":
        saturday = pd.Timestamp("2024-01-06")
        rows.append(bar(saturday, 104.01, 104.01, 104.01, 104.01, v=0.0))
        rows = sorted(rows, key=lambda r: r["date"])
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scenario",
        required=True,
        choices=["flat", "hold", "gap_a", "gap_b", "gap_entry", "gap_entry_warm", "trend_300", "weekend"],
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--symbol", default="SPY/USD")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = build(args.scenario)
    filename = f"{args.symbol.replace('/', '_')}-1d.feather"
    frame.to_feather(out_dir / filename)
    print(f"{args.scenario}: {len(frame)} 行 -> {out_dir / filename}")


if __name__ == "__main__":
    main()
