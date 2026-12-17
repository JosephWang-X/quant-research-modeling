"""共享账本的事件驱动策略引擎（STR-01 / BASE-03 试点）。

设计目标：
- 信号在 t 收盘产生，t+1 开盘执行；不使用未来数据；
- 组合约束在下单前生效：单笔风险、单股上限、最大仓位数、总风险、同股冷却；
- 费用与滑点进入现金路径，股数向下取整；
- 输出逐笔订单、日净值与指标，供审计与比较。

首版不启用板块 30% 限制（缺少历史板块映射），报告中列为已知偏差。
"""

from __future__ import annotations

import json
from hashlib import sha256
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from base02_xs_momentum import fee_amount, round_cent, solve_target_shares

if TYPE_CHECKING:
    from str03_sector import SectorScreen


TRADING_DAYS = 252


@dataclass
class PortfolioRules:
    risk_per_trade: float = 0.0025
    max_stock_weight: float = 0.10
    max_positions: int = 5
    max_total_risk: float = 0.0125
    fee_pct: float = 0.0005
    fee_min: float = 0.20
    slippage_bps: float = 5.0
    max_gap: float = 0.03
    stop_min: float = 0.01
    stop_max: float = 0.08
    cooldown_sessions: int = 5
    # 可选的单笔预算上限，仅用于对齐 Freqtrade 的固定 stake_amount。
    max_entry_stake: float | None = None


@dataclass
class StrategyConfig:
    name: str
    use_filters: bool = True
    rule_set: str = "str01"
    rules: PortfolioRules = field(default_factory=PortfolioRules)


@dataclass(frozen=True)
class CashAction:
    """日期均指开盘前已可使用该信息的首个交易日。"""

    effective: pd.Timestamp
    known_on: pd.Timestamp
    source: str
    cash_per_share: float | None = None
    amount_known_on: pd.Timestamp | None = None
    cash_available_on: pd.Timestamp | None = None

    def __post_init__(self) -> None:
        for field_name in ("effective", "known_on", "amount_known_on", "cash_available_on"):
            value = getattr(self, field_name)
            if value is None and field_name in {"amount_known_on", "cash_available_on"}:
                continue
            date = pd.Timestamp(value)
            if pd.isna(date) or date.tzinfo is not None or date.normalize() != date:
                raise ValueError(f"无效公司行动日期 {field_name}: {value}")
            object.__setattr__(self, field_name, date)
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("公司行动需要来源")
        if self.cash_per_share is None:
            if self.amount_known_on is not None or self.cash_available_on is not None:
                raise ValueError("金额未知时不能登记金额可知日或可用日")
        elif (not math.isfinite(self.cash_per_share) or self.cash_per_share < 0
              or self.amount_known_on is None):
            raise ValueError("公司行动现金须为非负有限金额，并登记金额可知日")
        if self.cash_available_on is not None and self.cash_available_on < self.effective:
            raise ValueError("现金可用日不能早于交割日")


def compute_features(df: pd.DataFrame, strategy: StrategyConfig) -> pd.DataFrame:
    out = df.copy()
    close, high, low, volume = out["close"], out["high"], out["low"], out["volume"]

    out["sma20"] = close.rolling(20).mean()
    out["dollar20"] = (close * volume).rolling(20).mean()
    eligible = (close >= 5) & (out["dollar20"] >= 20_000_000) & (close.rolling(252).count() >= 252)
    out["eligible"] = eligible.fillna(False)
    out["ret126"] = close / close.shift(126) - 1

    if strategy.rule_set == "str02":
        ema9 = close.ewm(span=9, adjust=False).mean()
        ema21 = close.ewm(span=21, adjust=False).mean()
        ema50 = close.ewm(span=50, adjust=False).mean()
        out["ema9"], out["ema21"], out["ema50"] = ema9, ema21, ema50
        ret63 = close / close.shift(63) - 1
        touched = (low <= 1.01 * ema21).rolling(3).max().fillna(0).astype(bool)
        three_above = (close > ema50).rolling(3).sum().eq(3)
        dry = volume.rolling(3).mean() < volume.shift(3).rolling(20).mean()
        confirm = (close > high.shift(1)) & (close > ema9)
        strong = (ret63 > 0) & eligible
        entry = (
            strong
            & (ema9 > ema21)
            & (ema21 > ema50)
            & (close > ema50)
            & touched
            & three_above
            & dry
            & confirm
        )
        out["entry_signal"] = entry.fillna(False)
        out["exit_signal"] = (close < ema9).fillna(False)
        out["stop_price"] = 0.995 * low.rolling(3).min()
        out["rank_ret"] = ret63
        out["sort_ret"] = out["ret126"]
        return out

    out["sma50"] = close.rolling(50).mean()
    out["sma150"] = close.rolling(150).mean()
    out["sma200"] = close.rolling(200).mean()
    out["low252"] = low.rolling(252).min()
    out["high252"] = high.rolling(252).max()

    trend = (
        (close > out["sma50"])
        & (out["sma50"] > out["sma150"])
        & (out["sma150"] > out["sma200"])
        & (out["sma200"] > out["sma200"].shift(21))
    )
    position = (close >= 1.25 * out["low252"]) & (close >= 0.75 * out["high252"])
    trigger = (close > high.shift(1).rolling(20).max()) & (
        volume >= 1.5 * volume.shift(1).rolling(20).mean()
    )

    span5 = (high.rolling(5).max() - low.rolling(5).min()) / close.rolling(5).mean()
    w1 = span5.shift(16)  # t-20..t-16
    w2 = span5.shift(11)  # t-15..t-11
    w3 = span5.shift(6)   # t-10..t-6
    w4 = span5.shift(1)   # t-5..t-1
    contracting = (w1 > w2) & (w2 > w3) & (w3 > w4)
    vol_dry = volume.shift(1).rolling(5).mean() < volume.shift(6).rolling(15).mean()

    base = trend & position & trigger & eligible
    out["entry_signal"] = (base & contracting & vol_dry if strategy.use_filters else base).fillna(False)
    out["exit_signal"] = (close < out["sma20"]).fillna(False)
    out["stop_price"] = 0.995 * low.rolling(5).min()
    out["rank_ret"] = out["ret126"]
    out["sort_ret"] = out["ret126"]
    return out


def add_cross_sectional_rank(
    features: dict[str, pd.DataFrame], member_matrix: pd.DataFrame | None = None
) -> None:
    returns = pd.DataFrame(
        {
            symbol: frame["rank_ret"].where(frame["eligible"])
            for symbol, frame in features.items()
        }
    ).sort_index()
    if member_matrix is not None:
        # E021B-1：截面排名只在“当时可见成员”内进行，避免用未入池标的改变分位阈值。
        mask = member_matrix.reindex(index=returns.index, columns=returns.columns).fillna(False).astype(bool)
        returns = returns.where(mask)
    ranks = returns.rank(axis=1, ascending=False, pct=True)
    for symbol, frame in features.items():
        frame["rs_rank"] = ranks[symbol].reindex(frame.index).to_numpy()


def build_member_matrix(
    membership: dict[pd.Timestamp, set[str]], index: pd.Index, columns: list[str]
) -> pd.DataFrame:
    """把逐 session 成员表展开成 (session × symbol) 布尔矩阵。

    首次已知成员之前保持空集。首日信号须由调用方提供上一交易日的真实名单。
    """
    if not membership:
        return pd.DataFrame(False, index=index, columns=columns)
    import bisect

    dates = sorted(membership)
    column_set = set(columns)
    pairs: list[tuple[pd.Timestamp, str]] = []
    for session in index:
        position = bisect.bisect_right(dates, session) - 1
        if position < 0:
            continue
        pairs.extend((session, symbol) for symbol in membership[dates[position]] if symbol in column_set)
    if not pairs:
        return pd.DataFrame(False, index=index, columns=columns)
    long = pd.DataFrame(pairs, columns=["session", "symbol"]).assign(member=True)
    wide = long.pivot_table(index="session", columns="symbol", values="member", aggfunc="max", fill_value=False)
    return wide.reindex(index=index, columns=columns, fill_value=False).astype(bool)


def prepare_signals(
    features: dict[str, pd.DataFrame],
    config: StrategyConfig,
    member_matrix: pd.DataFrame | None = None,
) -> None:
    if member_matrix is None:
        add_cross_sectional_rank(features)
    else:
        add_cross_sectional_rank(features, member_matrix)
    for symbol, frame in features.items():
        ranked = frame["entry_signal"] & (frame["rs_rank"] <= 0.20)
        frame["entry_signal_raw"] = ranked
        if member_matrix is not None:
            member = (
                member_matrix[symbol].reindex(frame.index).fillna(False).astype(bool)
                if symbol in member_matrix.columns
                else pd.Series(False, index=frame.index)
            )
            frame["member"] = member
            frame["entry_signal"] = ranked & frame["member"]
        else:
            frame["entry_signal"] = ranked
        frame["entry_prev"] = frame["entry_signal"].shift(1).fillna(False)
        frame["entry_prev_raw"] = frame["entry_signal_raw"].shift(1).fillna(False)
        frame["exit_prev"] = frame["exit_signal"].shift(1).fillna(False)
        frame["stop_prev"] = frame["stop_price"].shift(1)
        frame["ret126_prev"] = frame["ret126"].shift(1)
        frame["sort_ret_prev"] = frame["sort_ret"].shift(1)
        frame["eligible_prev"] = frame["eligible"].shift(1).fillna(False)


def metrics(
    nav: pd.Series, exposure: pd.Series, initial_cash: float, orders: list[dict],
    cash_events: tuple[dict, ...] = (),
) -> dict:
    daily = nav.pct_change().dropna()
    final = float(nav.iloc[-1])
    calendar_days = max((nav.index[-1] - nav.index[0]).days, 1)
    profits = [o["realized"] for o in orders if "realized" in o]
    profits += [event["realized"] for event in cash_events if "realized" in event]
    total_profit = sum(profits)
    top_profit = max(profits) if profits else 0.0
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
        "trades": len(profits),
        "total_fees": sum(o["fee"] for o in orders),
        "top_trade_profit_share": (top_profit / total_profit) if total_profit > 0 else None,
    }


def run(
    frames: dict[str, pd.DataFrame],
    config: StrategyConfig,
    start: pd.Timestamp,
    end: pd.Timestamp,
    initial_cash: float = 100000.0,
    terminal_liquidate: bool = True,
    membership: dict[pd.Timestamp, set[str]] | None = None,
    corporate_actions: dict[str, CashAction] | None = None,
    sector_screen: SectorScreen | None = None,
) -> dict:
    features = {
        symbol: compute_features(df, config) for symbol, df in frames.items()
    }
    member_matrix = None
    if membership is not None and features:
        all_sessions = pd.DatetimeIndex(sorted(set().union(*(f.index for f in features.values()))))
        member_matrix = build_member_matrix(membership, all_sessions, list(features))
    prepare_signals(features, config, member_matrix)
    if sector_screen is not None:
        if member_matrix is None:
            raise ValueError("板块试验需提供历史股票池")
        sector_screen.filter_entries(features, member_matrix)

    calendar = sorted(membership if membership is not None else set().union(*(f.index for f in frames.values())))
    previous_sessions = dict(zip(calendar[1:], calendar))
    sessions = [d for d in calendar if start <= d < end]
    if not sessions:
        raise ValueError("计分区间内没有交易日")
    last_session = sessions[-1]
    rules = config.rules
    slip = rules.slippage_bps / 10000.0

    cash = initial_cash
    positions: dict[str, dict] = {}
    receivables: dict[str, dict] = {}
    retired: set[str] = set()
    cooldown_until: dict[str, int] = {}
    last_price: dict[str, float] = {}
    # P09：产生退出意图但执行日没有有效开盘报价时，保留意图至下一有效开盘。
    pending_exits: dict[str, str] = {}
    terminal_uncleared: dict[str, dict] = {}
    # 计分首日也要使用预热区中已经完成的收盘价检查开盘跳空。
    for symbol, frame in frames.items():
        history = frame.loc[frame.index < start, "close"].dropna()
        if not history.empty:
            last_price[symbol] = float(history.iloc[-1])
    nav_rows: list[dict] = []
    orders: list[dict] = []
    exposure_rows: list[float] = []
    prev_close_equity = initial_cash
    funnel = {
        "candidates": 0,
        "rejected_not_member": 0,
        "rejected_gap": 0,
        "rejected_stop_distance": 0,
        "rejected_capacity": 0,
        "rejected_cash": 0,
        "buys": 0,
        "exits": {},
        "delistings": [],
        "rejections": [],
        "candidate_details": [],
    }
    if sector_screen is not None:
        funnel.update(rejected_sector_missing=0, rejected_sector_budget=0, sector_capped_buys=0)

    def row_at(symbol: str, session: pd.Timestamp) -> pd.Series | None:
        frame = features[symbol]
        if session not in frame.index:
            return None
        return frame.loc[session]

    def close_position(session: pd.Timestamp, symbol: str, price: float, reason: str) -> None:
        nonlocal cash
        pos = positions.pop(symbol)
        exec_px = price * (1 - slip)
        notional = pos["shares"] * exec_px
        fee = fee_amount(notional, rules.fee_pct, rules.fee_min)
        cash += notional - fee
        realized = notional - fee - pos["cost"]
        orders.append(
            {
                "session": str(session.date()),
                "symbol": symbol,
                "side": "sell",
                "shares": pos["shares"],
                "price": exec_px,
                "fee": fee,
                "reason": reason,
                "realized": realized,
            }
        )
        funnel["exits"][reason] = funnel["exits"].get(reason, 0) + 1
        cooldown_until[symbol] = sessions.index(session) + rules.cooldown_sessions + 1
        pending_exits.pop(symbol, None)

    for index, session in enumerate(sessions):
        # 前一已完成 session 的收盘快照；当天 close 只在收盘估值阶段写入
        prev_close = dict(last_price)
        terminal_today = terminal_liquidate and session == last_session

        previous_session = previous_sessions.get(session)
        # 公开且已生效的事件将头寸转成应收款。行情缺失本身不会产生卖单。
        for symbol, action in (corporate_actions or {}).items():
            if symbol in retired or session < max(action.effective, action.known_on):
                continue
            retired.add(symbol)
            position = positions.pop(symbol, None)
            if position is None:
                continue
            pending_exits.pop(symbol, None)
            receivables[symbol] = {
                "shares": position["shares"], "cost": position["cost"],
                "value": position["shares"] * last_price.get(symbol, position["entry"]),
                "amount_confirmed": False,
            }
            funnel["delistings"].append(
                {"session": str(session.date()), "symbol": symbol,
                 "status": "receivable_opened", "shares": position["shares"], "source": action.source}
            )
        for symbol, claim in list(receivables.items()):
            action = corporate_actions[symbol]
            if action.amount_known_on is None or session < action.amount_known_on:
                continue
            claim["value"] = claim["shares"] * action.cash_per_share
            claim["amount_confirmed"] = True
            if action.cash_available_on is None or session < action.cash_available_on:
                continue
            cash += claim["value"]
            funnel["delistings"].append(
                {"session": str(session.date()), "symbol": symbol, "status": "cash_settled",
                 "shares": claim["shares"], "proceeds": claim["value"],
                 "realized": claim["value"] - claim["cost"], "source": action.source}
            )
            funnel["exits"]["cash_settlement"] = funnel["exits"].get("cash_settlement", 0) + 1
            del receivables[symbol]

        # 阶段 1：开盘退出（终端、挂起意图、跳空止损、前日趋势退出），全部按开盘价，
        # 且优先于当天稍后可能出现的日内低点。
        for symbol in list(positions):
            row = row_at(symbol, session)
            valid_open = row is not None and not pd.isna(row["open"])
            pending = pending_exits.get(symbol)
            if pending is not None:
                if valid_open:
                    close_position(session, symbol, float(row["open"]), pending)
                elif terminal_today:
                    terminal_uncleared[symbol] = {
                        "shares": positions[symbol]["shares"],
                        "entry": positions[symbol]["entry"],
                        "reason": pending,
                    }
                continue
            if not valid_open:
                signal_row = row_at(symbol, previous_session)
                if signal_row is not None and bool(signal_row["exit_signal"]):
                    pending_exits[symbol] = "trend_exit"
                elif row is not None and bool(row.get("exit_prev", False)):
                    pending_exits[symbol] = "trend_exit"
                if terminal_today:
                    terminal_uncleared[symbol] = {
                        "shares": positions[symbol]["shares"],
                        "entry": positions[symbol]["entry"],
                        "reason": pending_exits.get(symbol, "terminal_no_quote"),
                    }
                continue
            open_px = float(row["open"])
            if terminal_today:
                close_position(session, symbol, open_px, "terminal")
                continue
            stop = positions[symbol]["stop"]
            if open_px <= stop:
                close_position(session, symbol, open_px, "stop_gap")
            elif bool(row.get("exit_prev", False)):
                close_position(session, symbol, open_px, "trend_exit")

        # 阶段 2：同批开盘入场。终端日不再新增仓位；跳空过滤只用前收盘。
        if not terminal_today:
            equity = prev_close_equity
            carried = set(positions) if sector_screen is not None else set()
            candidates = []
            for symbol, frame in features.items():
                if symbol in positions or symbol in retired or previous_session not in frame.index:
                    continue
                if cooldown_until.get(symbol, -1) > index:
                    continue
                row = row_at(symbol, session)
                if row is None:
                    continue
                if membership is not None and bool(row.get("entry_prev_raw", False)) and (
                    symbol not in membership[previous_session] or symbol not in membership[session]
                ):
                    funnel["rejected_not_member"] += 1
                    continue
                if not bool(row.get("entry_prev", False)) or not bool(row.get("eligible_prev", False)):
                    continue
                if pd.isna(row["open"]) or pd.isna(row["stop_prev"]):
                    continue
                candidates.append(
                    (
                        symbol,
                        float(row["sort_ret_prev"]) if pd.notna(row["sort_ret_prev"]) else -math.inf,
                        row,
                    )
                )

            candidates.sort(key=lambda item: (-item[1], item[0]))
            funnel["candidates"] += len(candidates)
            for symbol, score, row in candidates:
                funnel["candidate_details"].append(
                    {
                        "session": str(session.date()),
                        "symbol": symbol,
                        "sort_ret": None if score == -math.inf else score,
                        "open": float(row["open"]),
                        "stop": float(row["stop_prev"]),
                        "prior_close": prev_close.get(symbol),
                    }
                )

            for symbol, _, row in candidates:
                if len(positions) >= rules.max_positions:
                    funnel["rejected_capacity"] += 1
                    funnel["rejections"].append(
                        {"session": str(session.date()), "symbol": symbol, "reason": "capacity"}
                    )
                    continue
                sector = sector_screen.sector(session, symbol) if sector_screen is not None else None
                if sector_screen is not None and sector is None:
                    funnel["rejected_sector_missing"] += 1
                    funnel["rejections"].append(
                        {"session": str(session.date()), "symbol": symbol, "reason": "sector_missing"}
                    )
                    continue
                open_px = float(row["open"])
                prior_close = prev_close.get(symbol)
                if prior_close is not None and open_px > prior_close * (1 + rules.max_gap):
                    funnel["rejected_gap"] += 1
                    funnel["rejections"].append(
                        {
                            "session": str(session.date()),
                            "symbol": symbol,
                            "reason": "gap",
                            "prior_close": prior_close,
                            "open": open_px,
                        }
                    )
                    continue
                stop = float(row["stop_prev"])
                if stop <= 0 or stop >= open_px:
                    funnel["rejected_stop_distance"] += 1
                    funnel["rejections"].append(
                        {
                            "session": str(session.date()),
                            "symbol": symbol,
                            "reason": "stop_distance",
                            "open": open_px,
                            "stop": stop,
                        }
                    )
                    continue
                distance = (open_px - stop) / open_px
                if not (rules.stop_min <= distance <= rules.stop_max):
                    funnel["rejected_stop_distance"] += 1
                    funnel["rejections"].append(
                        {
                            "session": str(session.date()),
                            "symbol": symbol,
                            "reason": "stop_distance",
                            "open": open_px,
                            "stop": stop,
                            "distance": distance,
                        }
                    )
                    continue

                exec_px = open_px * (1 + slip)
                risk_per_share = exec_px - stop
                if risk_per_share <= 0:
                    funnel["rejected_stop_distance"] += 1
                    funnel["rejections"].append(
                        {"session": str(session.date()), "symbol": symbol, "reason": "stop_distance"}
                    )
                    continue
                shares_by_risk = math.floor(equity * rules.risk_per_trade / risk_per_share)
                shares_by_cap = math.floor(equity * rules.max_stock_weight / exec_px)
                used_risk = sum(
                    p["shares"] * max(p["entry"] - p["stop"], 0.0) for p in positions.values()
                )
                remaining_risk = equity * rules.max_total_risk - used_risk
                shares_by_total = (
                    math.floor(remaining_risk / risk_per_share) if remaining_risk > 0 else 0
                )
                budget = min(cash, equity * rules.max_stock_weight)
                if rules.max_entry_stake is not None:
                    budget = min(budget, rules.max_entry_stake)
                shares_by_cash = solve_target_shares(
                    budget, open_px, rules.fee_pct, rules.fee_min, slip
                )
                shares = min(shares_by_risk, shares_by_cap, shares_by_total, shares_by_cash)
                shares = math.floor(shares)
                if shares <= 0:
                    funnel["rejected_cash"] += 1
                    funnel["rejections"].append(
                        {
                            "session": str(session.date()),
                            "symbol": symbol,
                            "reason": "cash",
                            "cash": cash,
                            "budget": budget,
                        }
                    )
                    continue
                if sector_screen is not None:
                    # 旧仓取前收盘，新仓取当批实际成交价；分类缺失的旧仓沿用最近已记录标签。
                    held_value = 0.0
                    for other, position in positions.items():
                        tag = sector_screen.sector(session, other) or position["entry_sector"]
                        if tag == sector:
                            price = prev_close.get(other, position["entry"]) if other in carried else position["entry"]
                            held_value += position["shares"] * price
                    room = equity * sector_screen.max_sector_weight - held_value
                    capped = max(0, math.floor(room / exec_px))
                    if capped == 0:
                        funnel["rejected_sector_budget"] += 1
                        funnel["rejections"].append({"session": str(session.date()), "symbol": symbol,
                                                     "reason": "sector_budget", "sector": sector})
                        continue
                    if capped < shares:
                        funnel["sector_capped_buys"] += 1
                        shares = capped
                notional = shares * exec_px
                fee = fee_amount(notional, rules.fee_pct, rules.fee_min)
                if notional + fee > cash + 1e-9:
                    funnel["rejected_cash"] += 1
                    funnel["rejections"].append(
                        {
                            "session": str(session.date()),
                            "symbol": symbol,
                            "reason": "cash",
                            "cash": cash,
                            "required": notional + fee,
                        }
                    )
                    continue
                cash -= notional + fee
                funnel["buys"] += 1
                positions[symbol] = {
                    "shares": shares,
                    "entry": exec_px,
                    "stop": stop,
                    "cost": notional + fee,
                }
                orders.append(
                    {
                        "session": str(session.date()),
                        "symbol": symbol,
                        "side": "buy",
                        "shares": shares,
                        "price": exec_px,
                        "fee": fee,
                        "reason": "breakout",
                    }
                )
                if sector_screen is not None:
                    positions[symbol]["entry_sector"] = sector
                    orders[-1]["sector"] = sector
                    orders[-1]["sector_day_open_weight"] = (held_value + notional) / equity

        # 阶段 3：日内止损（新旧持仓统一处理）。该阶段不释放或改变本批开盘订单。
        for symbol in list(positions):
            if symbol in pending_exits:
                continue
            row = row_at(symbol, session)
            if row is None or pd.isna(row["low"]):
                continue
            stop = positions[symbol]["stop"]
            if float(row["low"]) <= stop:
                close_position(session, symbol, stop, "stop_intraday")

        # 阶段 4：收盘估值，当天 close 从这里开始进入 last_price。
        if sector_screen is not None:
            for symbol, position in positions.items():
                tag = sector_screen.sector(session, symbol)
                if tag is not None:
                    position["entry_sector"] = tag
        for symbol, frame in features.items():
            if session in frame.index and pd.notna(frame.loc[session, "close"]):
                last_price[symbol] = float(frame.loc[session, "close"])

        stock_value = sum(
            p["shares"] * last_price.get(symbol, p["entry"]) for symbol, p in positions.items()
        )
        claim_value = sum(claim["value"] for claim in receivables.values())
        nav = cash + stock_value + claim_value
        exposure_rows.append(stock_value / nav if nav > 0 else 0.0)
        nav_rows.append(
            {
                "session": str(session.date()),
                "nav": nav,
                "cash": cash,
                "stock": stock_value,
                "positions": {symbol: p["shares"] for symbol, p in positions.items()},
                "pending_exits": dict(pending_exits),
            }
        )
        if receivables:
            nav_rows[-1]["receivables"] = {symbol: dict(claim) for symbol, claim in receivables.items()}
        prev_close_equity = nav

    nav_series = pd.Series({pd.Timestamp(r["session"]): r["nav"] for r in nav_rows})
    exposure = pd.Series(
        {pd.Timestamp(r["session"]): e for r, e in zip(nav_rows, exposure_rows)}
    )
    result = {
        "strategy": config.name,
        "start": str(start.date()),
        "end": str(end.date()),
        "metrics": metrics(nav_series, exposure, initial_cash, orders, tuple(funnel["delistings"])),
        "funnel": funnel,
        "orders": orders,
        "final_positions": {k: v["shares"] for k, v in positions.items()},
        "pending_exits": dict(pending_exits),
        "uncleared": {
            symbol: {**info, "last_price": last_price.get(symbol)}
            for symbol, info in terminal_uncleared.items()
        },
        "universe": {
            "membership_used": membership is not None,
            "membership_sessions": len(membership) if membership else 0,
            "symbols_with_data": len(frames),
        },
        "daily": nav_rows,
    }
    if receivables:
        result["unsettled_receivables"] = receivables
    if any(r["cash"] < -0.01 for r in nav_rows):
        raise SystemExit("负现金，账本不守恒")
    return result


def load_frames(data_dir: Path, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp) -> dict:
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
        df = df.loc[(df.index >= start - pd.Timedelta(days=400)) & (df.index < end)]
        frames[symbol] = df[["open", "high", "low", "close", "volume"]]
    return frames


def input_fingerprints(data_dir: Path, symbols: list[str], membership: Path, actions: Path | None) -> dict:
    prices = {
        symbol: sha256((data_dir / f"{symbol.replace('/', '_')}-1d.feather").read_bytes()).hexdigest()
        for symbol in sorted(symbols)
    }
    return {
        "engine_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "membership_sha256": sha256(membership.read_bytes()).hexdigest(),
        "corporate_actions_sha256": sha256(actions.read_bytes()).hexdigest() if actions else None,
        "price_sha256": prices,
    }


def load_membership(path: Path) -> dict[pd.Timestamp, set[str]]:
    """读取 (session, symbol) 长表并转成 PIT 成员字典。"""
    frame = pd.read_feather(path)
    if "session" not in frame.columns or "symbol" not in frame.columns:
        raise SystemExit(f"membership file needs session/symbol columns: {path}")
    frame["session"] = pd.to_datetime(frame["session"]).dt.normalize()
    if frame[["session", "symbol"]].isna().any().any() or frame.duplicated(["session", "symbol"]).any():
        raise ValueError(f"成员快照有空值或重复: {path}")
    return {
        session: set(group["symbol"].astype(str))
        for session, group in frame.groupby("session", sort=False)
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--symbols", default=None, help="逗号分隔；与 --symbols-file 二选一")
    parser.add_argument("--symbols-file", default=None, help="每行一个标的；与 --symbols 二选一")
    parser.add_argument("--membership", default=None, help="PIT 成员长表 feather（E021B-1）")
    parser.add_argument("--corporate-actions", help="以标的为键的已确认现金公司行动 JSON")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--strategy", choices=["STR-01", "BASE-03", "STR-02"], default="STR-01")
    parser.add_argument("--initial-cash", type=float, default=100000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if args.symbols and args.symbols_file:
        raise SystemExit("use either --symbols or --symbols-file, not both")
    if args.symbols_file:
        symbols = [
            line.strip()
            for line in Path(args.symbols_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    else:
        symbols = [s.strip() for s in (args.symbols or "").split(",") if s.strip()]
    if not symbols:
        raise SystemExit("no symbols given")
    if len(symbols) != len(set(symbols)):
        raise SystemExit("运行名单有重复标的")
    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    membership = load_membership(Path(args.membership)) if args.membership else None
    inputs = None
    if membership is not None:
        from e021b_1_membership import nyse_sessions

        required = nyse_sessions(str((start - pd.Timedelta(days=14)).date()), str((end - pd.Timedelta(days=1)).date()))
        required_dates = [max(date for date in required if date < start)] + [date for date in required if date >= start]
        if set(required_dates) - membership.keys():
            raise SystemExit("成员快照缺交易日或计分首日前一交易日")
        inputs = input_fingerprints(Path(args.data_dir), symbols, Path(args.membership),
                                    Path(args.corporate_actions) if args.corporate_actions else None)
    frames = load_frames(Path(args.data_dir), symbols, start, end)
    if args.strategy == "STR-02":
        rules = PortfolioRules(stop_max=0.05)
        config = StrategyConfig(name="STR-02", rule_set="str02", rules=rules)
    else:
        config = StrategyConfig(
            name=args.strategy,
            use_filters=args.strategy == "STR-01",
            rule_set="str01",
        )
    actions = None
    if args.corporate_actions:
        raw_actions = json.loads(Path(args.corporate_actions).read_text(encoding="utf-8"))
        actions = {symbol: CashAction(**record) for symbol, record in raw_actions.items()}
    result = run(frames, config, start, end, args.initial_cash, membership=membership, corporate_actions=actions)
    if inputs is not None:
        result["inputs"] = inputs
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
