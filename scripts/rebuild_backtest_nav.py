"""从回测交易重建逐日净值，并生成等权持有对照。

用途：
- 不依赖引擎钱包统计，独立重建现金、持仓、市值、净值、暴露与回撤；
- 检查逐日守恒与负现金；
- 对同一组标的发生成等权买入持有对照，使用相同的入场时点、费用与终端清算。

用法：
    python scripts/rebuild_backtest_nav.py \
        --zip <结果.zip> --strategy Base01EtfTrend \
        --data-dir user_data/data/alpacastocks_iex_split \
        --symbols SPY/USD,QQQ/USD --start 2024-01-02 --end 2026-10-01 \
        --out reports/12-n3-base01-nav.json
"""

from __future__ import annotations

import argparse
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

from audit_backtest import load_main_result
from base00_buyhold import compute_entry_cost, round_cent

TRADING_DAYS = 252


def load_prices(data_dir: Path, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> dict:
    frames = {}
    for symbol in symbols:
        path = data_dir / f"{symbol.replace('/', '_')}-1d.feather"
        df = pd.read_feather(path)
        df["session"] = (
            pd.to_datetime(df["date"], utc=True)
            .dt.tz_convert("America/New_York")
            .dt.normalize()
            .dt.tz_localize(None)
        )
        df = df.sort_values("session").set_index("session")
        df = df.loc[(df.index >= start) & (df.index < end)]
        frames[symbol] = df[["open", "close"]]
    return frames


def metrics(nav: pd.Series, exposure: pd.Series, initial_cash: float) -> dict:
    daily = nav.pct_change().dropna()
    calendar_days = max((nav.index[-1] - nav.index[0]).days, 1)
    final = float(nav.iloc[-1])
    return {
        "sessions": len(nav),
        "initial_cash": initial_cash,
        "final_value": final,
        "total_return": final / initial_cash - 1,
        "annualized_return": (final / initial_cash) ** (365.25 / calendar_days) - 1,
        "volatility": float(daily.std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(daily) > 1 else 0.0,
        "sharpe_rf0": float(daily.mean() / daily.std(ddof=1) * math.sqrt(TRADING_DAYS))
        if len(daily) > 1 and daily.std(ddof=1) > 0
        else 0.0,
        "max_drawdown": float((nav / nav.cummax() - 1).min()),
        "avg_market_exposure": float(exposure.mean()),
    }


def rebuild_trades(
    data_dir: Path,
    zip_path: Path,
    strategy: str,
    symbols: list[str],
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_cash: float,
    fee_min: float,
) -> dict:
    frames = load_prices(data_dir, symbols, start, end)
    sessions = sorted(set().union(*(df.index for df in frames.values())))
    trades = load_main_result(zip_path)["strategy"][strategy]["trades"]

    events = []
    for trade in trades:
        if trade.get("is_open"):
            continue
        pair = trade["pair"]
        open_session = pd.Timestamp(pd.Timestamp(trade["open_date"]).tz_convert("America/New_York").date())
        close_session = pd.Timestamp(pd.Timestamp(trade["close_date"]).tz_convert("America/New_York").date())
        events.append(
            {
                "session": open_session,
                "side": "buy",
                "pair": pair,
                "shares": float(trade["amount"]),
                "price": float(trade["open_rate"]),
                "fee": float(trade.get("fee_open") or 0.0),
                "stake": float(trade.get("stake_amount") or 0.0),
            }
        )
        events.append(
            {
                "session": close_session,
                "side": "sell",
                "pair": pair,
                "shares": float(trade["amount"]),
                "price": float(trade["close_rate"]),
                "fee": float(trade.get("fee_close") or 0.0),
                "stake": 0.0,
            }
        )
    events.sort(key=lambda e: (e["session"], 0 if e["side"] == "sell" else 1))

    cash = initial_cash
    positions: dict[str, float] = {}
    last_price: dict[str, float] = {}
    event_index = 0
    nav_rows = []
    violations = []

    for session in sessions:
        # 更新最近可用收盘价
        for symbol, df in frames.items():
            if session in df.index and pd.notna(df.loc[session, "close"]):
                last_price[symbol] = float(df.loc[session, "close"])

        while event_index < len(events) and events[event_index]["session"] <= session:
            event = events[event_index]
            event_index += 1
            value = event["shares"] * event["price"]
            fee = value * event["fee"]
            if event["side"] == "buy":
                spend = event["stake"] + fee if event["stake"] else value + fee
                cash -= spend
                positions[event["pair"]] = positions.get(event["pair"], 0.0) + event["shares"]
            else:
                cash += value - fee
                positions[event["pair"]] = positions.get(event["pair"], 0.0) - event["shares"]
                if positions[event["pair"]] <= 1e-12:
                    positions.pop(event["pair"], None)
            # 允许一分钱以内的浮点/取整误差；更深的负现金视为守恒失败
            if cash < -0.01:
                violations.append({"session": str(session.date()), "cash": cash, "side": event["side"]})

        stock_value = sum(
            shares * last_price.get(symbol, 0.0) for symbol, shares in positions.items()
        )
        nav = cash + stock_value
        nav_rows.append(
            {
                "session": str(session.date()),
                "cash": cash,
                "stock_value": stock_value,
                "nav": nav,
                "exposure": stock_value / nav if nav > 0 else 0.0,
            }
        )

    nav_series = pd.Series(
        {pd.Timestamp(row["session"]): row["nav"] for row in nav_rows}
    )
    exposure = pd.Series(
        {pd.Timestamp(row["session"]): row["exposure"] for row in nav_rows}
    )
    result = {
        "source": "trades_rebuild",
        "zip": str(zip_path),
        "strategy": strategy,
        "metrics": metrics(nav_series, exposure, initial_cash),
        "violations": violations,
        "daily": nav_rows,
    }
    if violations:
        raise SystemExit(f"现金守恒失败: {violations[:3]}")
    return result


def equal_weight_buyhold(
    frames: dict[str, pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_cash: float,
    fee_pct: float,
    fee_min: float,
    slippage_bps: float,
) -> dict:
    symbols = sorted(frames)
    sessions = sorted(set().union(*(df.index for df in frames.values())))
    sessions = [d for d in sessions if start <= d < end]
    slip = slippage_bps / 10000.0
    per_symbol = initial_cash / len(symbols)

    cash_left = 0.0
    positions: dict[str, float] = {}
    entry_fees = 0.0
    for symbol in symbols:
        df = frames[symbol]
        first = sessions[0]
        if first not in df.index:
            continue
        px = float(df.loc[first, "open"]) * (1 + slip)
        entry = compute_entry_cost(per_symbol, px, fee_pct, fee_min)
        positions[symbol] = entry["shares"]
        cash_left += entry["cash_left"]
        entry_fees += entry["fee"]

    last_session = sessions[-1]
    exit_value = 0.0
    exit_fees = 0.0
    for symbol, shares in positions.items():
        df = frames[symbol]
        if last_session not in df.index:
            continue
        px = float(df.loc[last_session, "open"]) * (1 - slip)
        notional = shares * px
        exit_value += notional
        exit_fees += round_cent(max(fee_min, notional * fee_pct))
    final = cash_left + exit_value - exit_fees

    nav_rows = []
    last_price = {}
    for session in sessions:
        for symbol, df in frames.items():
            if session in df.index and pd.notna(df.loc[session, "close"]):
                last_price[symbol] = float(df.loc[session, "close"])
        stock = sum(shares * last_price.get(s, 0.0) for s, shares in positions.items())
        nav = final if session == last_session else cash_left + stock
        nav_rows.append({"session": str(session.date()), "nav": nav})

    nav_series = pd.Series({pd.Timestamp(r["session"]): r["nav"] for r in nav_rows})
    exposure = pd.Series(1.0, index=nav_series.index)
    return {
        "source": "equal_weight_buyhold",
        "symbols": symbols,
        "metrics": metrics(nav_series, exposure, initial_cash),
        "daily": nav_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--initial-cash", type=float, default=100000)
    parser.add_argument("--fee-pct", type=float, default=0.0005)
    parser.add_argument("--fee-min", type=float, default=0.20)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    frames = load_prices(Path(args.data_dir), symbols, start, end)

    rebuilt = rebuild_trades(
        Path(args.data_dir), Path(args.zip), args.strategy, symbols, start, end,
        args.initial_cash, args.fee_min,
    )
    benchmark = equal_weight_buyhold(
        frames, start, end, args.initial_cash, args.fee_pct, args.fee_min, args.slippage_bps
    )
    payload = {
        "start": args.start,
        "end": args.end,
        "strategy": rebuilt,
        "equal_weight_buyhold": benchmark,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(
        {
            "strategy": rebuilt["metrics"],
            "equal_weight": benchmark["metrics"],
            "violations": len(rebuilt["violations"]),
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
