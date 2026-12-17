"""BASE-00：SPY / QQQ 买入持有基准。

口径与策略实验保持一致：
- 计分区间 [start, end) 的第一个 session 视为信号日，下一 session 开盘买入；
- 最后一个 session 收盘卖出（期末估值）；
- 每边费用 max(0.20, 成交额×0.05%)，滑点按 bps 计；
- 现金收益暂设 0，报告中注明不含股息。

用法：
    python scripts/base00_buyhold.py --data-dir user_data/data/alpacastocks_split \
        --symbol SPY/USD --start 2024-01-02 --end 2026-10-01 \
        --out reports/base/base00_SPY.json
"""

from __future__ import annotations

import argparse
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd


TRADING_DAYS = 252


def round_cent(value: float) -> float:
    """费用四舍五入到分。"""
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def compute_entry_cost(
    budget: float,
    price: float,
    fee_pct: float,
    fee_min: float,
    qty_precision: float = 1e-9,
) -> dict:
    """求满足 N + max(m, f×N) ≤ B 的最大股数，并按实际成交额计费。

    与回测引擎独立实现同一公式，用于交叉验证。
    """
    empty = {"shares": 0.0, "notional": 0.0, "fee": 0.0, "cash_left": budget}
    if budget <= 0 or price <= 0 or qty_precision <= 0:
        return empty
    if budget * fee_pct >= fee_min * (1 + fee_pct):
        investable = budget / (1 + fee_pct)
    else:
        investable = budget - fee_min
    if investable <= 0:
        return empty
    shares = math.floor(investable / price / qty_precision) * qty_precision
    for _ in range(3):
        notional = shares * price
        fee = round_cent(max(fee_min, notional * fee_pct))
        if notional + fee <= budget + 1e-9:
            return {
                "shares": shares,
                "notional": notional,
                "fee": fee,
                "cash_left": budget - notional - fee,
            }
        max_notional = budget - fee
        if max_notional <= 0:
            break
        shares = math.floor(max_notional / price / qty_precision) * qty_precision
    return empty


def load_sessions(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_feather(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df["session_date"] = df["date"].dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
    df = df.sort_values("date").reset_index(drop=True)
    df = df[(df["session_date"] >= start) & (df["session_date"] < end)]
    return df.reset_index(drop=True)


def run(
    df: pd.DataFrame,
    initial_cash: float,
    fee_pct: float,
    fee_min: float,
    slippage_bps: float,
) -> tuple[pd.Series, dict]:
    if len(df) < 3:
        raise SystemExit("有效 session 不足 3 个，无法构造基准")

    slip = slippage_bps / 10000.0
    # 与策略同一有效开始日：计分首日开盘买入，期末最后 session 收盘卖出
    entry_row = df.iloc[0]
    entry_price = float(entry_row["open"]) * (1 + slip)
    entry = compute_entry_cost(initial_cash, entry_price, fee_pct, fee_min)
    if entry["shares"] <= 0:
        raise SystemExit("预算不足以支付最低费用和一手数量")
    shares = entry["shares"]
    entry_fee = entry["fee"]

    # 与引擎的期末强平一致：最后一个 session 开盘卖出
    exit_price = float(df.iloc[-1]["open"]) * (1 - slip)
    exit_value = shares * exit_price
    exit_fee = round_cent(max(fee_min, exit_value * fee_pct))
    final_cash = exit_value - exit_fee

    # 日净值：持有后按收盘计价，最后一天为卖出后现金
    nav = pd.Series(index=df.index, dtype=float)
    for i in range(len(df)):
        nav.iloc[i] = shares * float(df.iloc[i]["close"])
    nav.iloc[-1] = final_cash

    daily_ret = nav.pct_change().dropna()
    total_return = final_cash / initial_cash - 1
    entry_date = df.iloc[0]["session_date"]
    exit_date = df.iloc[-1]["session_date"]
    calendar_days = max((exit_date - entry_date).days, 1)
    annualized = (final_cash / initial_cash) ** (365.25 / calendar_days) - 1
    vol = float(daily_ret.std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(daily_ret) > 1 else 0.0
    sharpe = (
        float(daily_ret.mean() / daily_ret.std(ddof=1) * math.sqrt(TRADING_DAYS))
        if len(daily_ret) > 1 and daily_ret.std(ddof=1) > 0
        else 0.0
    )
    running_max = nav.cummax()
    max_drawdown = float((nav / running_max - 1).min())

    metrics = {
        "initial_cash": initial_cash,
        "final_cash": final_cash,
        "total_return": total_return,
        "annualized_return": annualized,
        "volatility": vol,
        "sharpe_rf0": sharpe,
        "max_drawdown": max_drawdown,
        "sessions": len(nav),
        "trading_days_held": len(nav),
        "calendar_days": calendar_days,
        "entry_session": str(df.iloc[0]["session_date"].date()),
        "entry_price": entry_price,
        "exit_session": str(df.iloc[-1]["session_date"].date()),
        "exit_price": exit_price,
        "shares": shares,
        "entry_fee": entry_fee,
        "exit_fee": exit_fee,
        "total_fees": entry_fee + exit_fee,
        "trades": 1,
        "exposure": 1.0,
        "dividends": 0.0,
        "cash_yield": 0.0,
    }
    return nav, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True, help="半开区间终点，不含当日")
    parser.add_argument("--initial-cash", type=float, default=100000)
    parser.add_argument("--fee-pct", type=float, default=0.0005)
    parser.add_argument("--fee-min", type=float, default=0.20)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    filename = f"{args.symbol.replace('/', '_')}-1d.feather"
    path = Path(args.data_dir) / filename
    if not path.exists():
        raise SystemExit(f"数据文件不存在: {path}")

    start = pd.Timestamp(args.start)
    end = pd.Timestamp(args.end)
    df = load_sessions(path, start, end)
    nav, metrics = run(df, args.initial_cash, args.fee_pct, args.fee_min, args.slippage_bps)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "strategy": "BASE-00",
        "symbol": args.symbol,
        "start": args.start,
        "end": args.end,
        "data_file": str(path),
        "metrics": metrics,
        "nav": [
            {"session": str(d.date()), "nav": float(v)}
            for d, v in zip(df["session_date"], nav)
        ],
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
