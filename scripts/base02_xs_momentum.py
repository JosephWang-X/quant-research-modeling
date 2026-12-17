"""BASE-02：月度横截面动量基准（N3 修订版）。

规则：
- 月末由交易所日历判定，信号在月末 session 收盘产生，下一有效交易日开盘调仓；
- 保留计分起点之前的最后一个月末信号（其执行日落在计分区间内）；
- 按过去 126 个交易日收益排名，取正收益前 N 名，每只目标权重 10%；
- full 模式：先卖超配与不入选仓位，再买欠配到目标权重；hold 模式只买未持有、不补仓；
- 开盘调仓预算使用上一已完成 session 的收盘权益 E_t，冻结同一批订单；
- 缺报价不能成交时保留持仓与待执行退出，估值使用最近可用价；
- 最后 session 开盘清算，与 BASE-00/01 的终端口径一致（可关闭）。

输出逐笔订单、调仓快照、日净值与暴露指标，便于守恒核对。
"""

from __future__ import annotations

import argparse
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal


LOOKBACK = 126
TRADING_DAYS = 252
QTY_PRECISION = 1e-9


def round_cent(value: float) -> float:
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def fee_amount(notional: float, fee_pct: float, fee_min: float) -> float:
    return round_cent(max(fee_min, notional * fee_pct))


def load_universe(
    data_dir: Path, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp
) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        path = data_dir / f"{symbol.replace('/', '_')}-1d.feather"
        if not path.exists():
            raise SystemExit(f"缺少数据文件: {path}")
        df = pd.read_feather(path)
        df["session"] = (
            pd.to_datetime(df["date"], utc=True)
            .dt.tz_convert("America/New_York")
            .dt.normalize()
            .dt.tz_localize(None)
        )
        df = df.sort_values("session").set_index("session")
        df = df.loc[(df.index >= start - pd.Timedelta(days=300)) & (df.index < end)]
        frames[symbol] = df[["open", "close"]]
    return frames


def monthly_execution_map(
    start: pd.Timestamp, end: pd.Timestamp
) -> dict[pd.Timestamp, pd.Timestamp]:
    """返回 {执行日: 信号日}，保留 start 之前最后一个月末的信号。"""
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(
        start_date=(start - pd.Timedelta(days=70)).date(),
        end_date=(end + pd.Timedelta(days=30)).date(),
    )
    index = pd.DatetimeIndex(schedule.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    sessions = pd.DatetimeIndex(sorted(set(index.date)))

    month = pd.Series(sessions).dt.to_period("M")
    month_ends = pd.Series(sessions).groupby(month).max().sort_values()
    mapping: dict[pd.Timestamp, pd.Timestamp] = {}
    for signal_day in month_ends:
        later = sessions[sessions > signal_day]
        if not len(later):
            continue
        execution_day = later[0]
        if start <= execution_day < end:
            mapping[execution_day] = signal_day
    return mapping


def signal_targets(
    frames: dict[str, pd.DataFrame], signal_day: pd.Timestamp, top_n: int
) -> list[str]:
    scores: dict[str, float] = {}
    for symbol, df in frames.items():
        history = df.loc[df.index <= signal_day, "close"]
        if len(history) < LOOKBACK + 1:
            continue
        ret = float(history.iloc[-1] / history.iloc[-1 - LOOKBACK] - 1)
        if ret > 0:
            scores[symbol] = ret
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [symbol for symbol, _ in ranked[:top_n]]


def solve_target_shares(
    budget: float,
    price: float,
    fee_pct: float,
    fee_min: float,
    slip: float,
) -> float:
    """给定预算，求满足成交额 + 费用 ≤ 预算的最大股数。"""
    exec_price = price * (1 + slip)
    if budget <= 0 or exec_price <= 0:
        return 0.0
    total_budget = budget
    if budget * fee_pct >= fee_min * (1 + fee_pct):
        investable = budget / (1 + fee_pct)
    else:
        investable = budget - fee_min
    if investable <= 0:
        return 0.0
    shares = math.floor(investable / exec_price / QTY_PRECISION) * QTY_PRECISION
    for _ in range(3):
        notional = shares * exec_price
        fee = fee_amount(notional, fee_pct, fee_min)
        if notional + fee <= total_budget + 1e-9:
            return shares
        investable = total_budget - fee
        if investable <= 0:
            return 0.0
        shares = math.floor(investable / exec_price / QTY_PRECISION) * QTY_PRECISION
    return 0.0


def run(
    frames: dict[str, pd.DataFrame],
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_cash: float,
    top_n: int,
    weight: float,
    fee_pct: float,
    fee_min: float,
    slippage_bps: float,
    mode: str = "full",
    terminal_liquidate: bool = True,
) -> dict:
    if mode not in {"full", "hold"}:
        raise ValueError(f"未知模式: {mode}")

    execution_map = monthly_execution_map(start, end)
    all_sessions = sorted(set().union(*(df.index for df in frames.values())))
    all_sessions = [d for d in all_sessions if start <= d < end]
    last_session = all_sessions[-1] if all_sessions else None

    slip = slippage_bps / 10000.0
    cash = initial_cash
    positions: dict[str, float] = {}
    last_prices: dict[str, float] = {}
    pending_exits: set[str] = set()
    nav_series: list[tuple[pd.Timestamp, float]] = []
    orders: list[dict] = []
    snapshots: list[dict] = []
    total_fees = 0.0
    rebalances = 0
    days_with_position = 0
    exposure_ratios: list[float] = []
    prev_close_equity = initial_cash

    def price(symbol: str, session: pd.Timestamp, field: str) -> float | None:
        df = frames[symbol]
        if session not in df.index:
            return None
        value = df.loc[session, field]
        return float(value) if pd.notna(value) else None

    def mark_price(symbol: str) -> float | None:
        return last_prices.get(symbol)

    def portfolio_value() -> float:
        value = cash
        for symbol, shares in positions.items():
            px = mark_price(symbol)
            if px is not None:
                value += shares * px
        return value

    def record_order(
        session: pd.Timestamp, symbol: str, side: str, shares: float, px: float, fee: float
    ) -> None:
        orders.append(
            {
                "session": str(session.date()),
                "symbol": symbol,
                "side": side,
                "shares": shares,
                "price": px,
                "notional": shares * px,
                "fee": fee,
            }
        )

    def sell(session: pd.Timestamp, symbol: str, shares: float) -> bool:
        nonlocal cash, total_fees
        px = price(symbol, session, "open")
        if px is None or shares <= 0:
            pending_exits.add(symbol)
            return False
        exec_px = px * (1 - slip)
        notional = shares * exec_px
        fee = fee_amount(notional, fee_pct, fee_min)
        cash += notional - fee
        total_fees += fee
        positions[symbol] -= shares
        if positions[symbol] <= QTY_PRECISION:
            positions.pop(symbol)
            pending_exits.discard(symbol)
        record_order(session, symbol, "sell", shares, exec_px, fee)
        return True

    def buy(session: pd.Timestamp, symbol: str, budget: float) -> bool:
        nonlocal cash, total_fees
        px = price(symbol, session, "open")
        if px is None or budget <= 0:
            return False
        shares = solve_target_shares(budget, px, fee_pct, fee_min, slip)
        if shares <= 0:
            return False
        exec_px = px * (1 + slip)
        notional = shares * exec_px
        fee = fee_amount(notional, fee_pct, fee_min)
        if notional + fee > cash + 1e-9:
            return False
        cash -= notional + fee
        total_fees += fee
        positions[symbol] = positions.get(symbol, 0.0) + shares
        record_order(session, symbol, "buy", shares, exec_px, fee)
        return True

    for session in all_sessions:
        for symbol, df in frames.items():
            if session in df.index:
                close = df.loc[session, "close"]
                if pd.notna(close):
                    last_prices[symbol] = float(close)

        if session in execution_map:
            signal_day = execution_map[session]
            targets = signal_targets(frames, signal_day, top_n)
            rebalances += 1
            equity = prev_close_equity
            target_notional = equity * weight

            snapshot = {
                "session": str(session.date()),
                "signal_day": str(signal_day.date()),
                "targets": targets,
                "equity_prev_close": equity,
                "cash_before": cash,
                "positions_before": {k: v for k, v in positions.items()},
            }

            target_shares: dict[str, float] = {}
            for symbol in targets:
                px = price(symbol, session, "open")
                if px is None:
                    continue
                target_shares[symbol] = solve_target_shares(
                    target_notional, px, fee_pct, fee_min, slip
                )

            # 先卖出：不入选的全部卖出；入选但超配的卖出差额
            for symbol in list(positions):
                if symbol not in positions:
                    continue
                if symbol not in targets:
                    sell(session, symbol, positions[symbol])
                    continue
                if mode == "hold":
                    continue
                excess = positions[symbol] - target_shares.get(symbol, 0.0)
                if excess > QTY_PRECISION:
                    sell(session, symbol, excess)

            # 再买入欠配
            for symbol in targets:
                if mode == "hold" and symbol in positions:
                    continue
                px = price(symbol, session, "open")
                if px is None:
                    continue
                target = target_shares.get(symbol, 0.0)
                have = positions.get(symbol, 0.0)
                need = target - have
                if need <= QTY_PRECISION:
                    continue
                needed_budget = need * px * (1 + slip)
                buy(session, symbol, min(needed_budget, cash))

            snapshot.update(
                {
                    "cash_after": cash,
                    "positions_after": {k: v for k, v in positions.items()},
                }
            )
            snapshots.append(snapshot)

        if terminal_liquidate and session == last_session:
            for symbol in list(positions):
                sell(session, symbol, positions[symbol])

        value = portfolio_value()
        nav_series.append((session, value))
        prev_close_equity = value
        stock_value = sum(
            shares * mark_price(symbol)
            for symbol, shares in positions.items()
            if mark_price(symbol) is not None
        )
        exposure_ratios.append(stock_value / value if value > 0 else 0.0)
        if positions:
            days_with_position += 1

    nav = pd.Series(dict(nav_series)).sort_index()
    final_value = float(nav.iloc[-1]) if len(nav) else initial_cash
    daily_ret = nav.pct_change().dropna()
    calendar_days = max((nav.index[-1] - nav.index[0]).days, 1)

    return {
        "strategy": "BASE-02",
        "mode": mode,
        "terminal_liquidate": terminal_liquidate,
        "start": str(start.date()),
        "end": str(end.date()),
        "initial_cash": initial_cash,
        "final_value": final_value,
        "total_return": final_value / initial_cash - 1,
        "annualized_return": (final_value / initial_cash) ** (365.25 / calendar_days) - 1
        if final_value > 0
        else -1.0,
        "volatility": float(daily_ret.std(ddof=1) * math.sqrt(TRADING_DAYS))
        if len(daily_ret) > 1
        else 0.0,
        "sharpe_rf0": float(daily_ret.mean() / daily_ret.std(ddof=1) * math.sqrt(TRADING_DAYS))
        if len(daily_ret) > 1 and daily_ret.std(ddof=1) > 0
        else 0.0,
        "max_drawdown": float((nav / nav.cummax() - 1).min()) if len(nav) else 0.0,
        "sessions": len(nav),
        "rebalances": rebalances,
        "trades": len(orders),
        "total_fees": total_fees,
        "final_positions": {k: v for k, v in positions.items() if v > 0},
        "cash": cash,
        "cash_ratio_end": cash / final_value if final_value > 0 else 0.0,
        "exposure_days": days_with_position / len(nav) if len(nav) else 0.0,
        "avg_market_exposure": float(sum(exposure_ratios) / len(exposure_ratios))
        if exposure_ratios
        else 0.0,
        "pending_exits": sorted(pending_exits),
        "orders": orders,
        "rebalance_snapshots": snapshots,
        "nav": [{"session": str(d.date()), "nav": float(v)} for d, v in nav.items()],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--initial-cash", type=float, default=100000)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--weight", type=float, default=0.10)
    parser.add_argument("--fee-pct", type=float, default=0.0005)
    parser.add_argument("--fee-min", type=float, default=0.20)
    parser.add_argument("--slippage-bps", type=float, default=5.0)
    parser.add_argument("--mode", choices=["full", "hold"], default="full")
    parser.add_argument("--no-terminal-liquidation", action="store_true")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    frames = load_universe(Path(args.data_dir), symbols, start, end)
    result = run(
        frames,
        start,
        end,
        args.initial_cash,
        args.top_n,
        args.weight,
        args.fee_pct,
        args.fee_min,
        args.slippage_bps,
        mode=args.mode,
        terminal_liquidate=not args.no_terminal_liquidation,
    )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k not in {"nav", "orders", "rebalance_snapshots"}}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
