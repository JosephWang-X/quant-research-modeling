"""STR-01 的 Freqtrade 原生研究接线。

与辅助引擎共享同一规则定义：
- 趋势、位置、126 日强度前 20%、收缩、缩量、20 日放量突破；
- 次日开盘入场，跳空 >3% 或止损距离不在 1%–8% 时拒单；
- 单笔风险 0.25%、单股 10%、总风险 1.25%、冷却 5 个 session；
- 止损固定为信号日 0.995×min(Low[t-4..t])，收盘跌破 SMA20 退出。

已知无法由 Freqtrade 原生表达、需在报告中列为缺口的项：
- 同日多信号按 126 日收益降序分配（引擎按 pairlist 顺序处理）；
- 开盘整批退出→入场→日内止损的全局阶段（Freqtrade 按 pair 顺序处理）；
- 冻结上一 session 收盘权益（custom_stake_amount 使用钱包口径）。
"""

import json
import logging
import math
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal
import talib.abstract as ta
from freqtrade.persistence import Trade
from freqtrade.strategy import IStrategy


logger = logging.getLogger(__name__)


class Str01Breakout(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1d"
    can_short = False
    # 日线 252 个交易日约需 365 个日历日；Freqtrade 按 timeframe 秒数
    # 回溯预热，设为 420 天才能保证计分首日已有 252 个交易日。
    startup_candle_count = 420
    minimal_roi = {"0": 1000.0}
    stoploss = -0.99
    use_custom_stoploss = True
    trailing_stop = False
    process_only_new_candles = True
    position_adjustment_enable = False

    max_gap = 0.03
    stop_min = 0.01
    stop_max = 0.08
    cooldown_sessions = 5
    risk_per_trade = 0.0025
    max_stock_weight = 0.10
    max_total_risk = 0.0125

    # 上一已完成 session 收盘权益快照，供开盘共同预算使用
    _prev_close_equity: float | None = None
    _equity_day = None
    _equity_value: float | None = None

    @staticmethod
    def _open_entry_fees() -> float:
        """回测钱包在持仓未平仓时不扣入场费；快照需按真实现金扣除。"""
        total = 0.0
        for trade in Trade.get_open_trades():
            total += float(getattr(trade, "stake_amount", 0.0)) * float(
                getattr(trade, "fee_open", 0.0) or 0.0
            )
        return total

    def _session_equity(self, current_time) -> float:
        """按 session 冻结权益：现金 + 持仓 × 信号日收盘。

        回测中 bot_loop_start 的 DataProvider 缓存滞后约两个 session，
        不能在那里取上一收盘；入场回调时 analyzed 截止到信号日，才可用。
        同一 session 的后续订单复用第一次计算的值。
        """
        day = current_time.date()
        if self._equity_day == day and self._equity_value is not None:
            return self._equity_value
        currency = self.config.get("stake_currency", "USD")
        equity = float(self.wallets.get_free(currency)) - self._open_entry_fees()
        for trade in Trade.get_open_trades():
            row = self._signal_row(trade.pair, current_time)
            if row is None:
                equity += float(trade.stake_amount)
            else:
                equity += float(trade.amount) * float(row["close"])
        self._equity_day = day
        self._equity_value = equity
        return equity

    def backtest_session_snapshot(self, current_time) -> float:
        """X4 调度器在每个 session 开盘退出前调用，冻结上一收盘权益。"""
        return self._session_equity(current_time)

    def informative_pairs(self):
        return []

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df["sma20"] = ta.SMA(df, timeperiod=20)
        df["sma50"] = ta.SMA(df, timeperiod=50)
        df["sma150"] = ta.SMA(df, timeperiod=150)
        df["sma200"] = ta.SMA(df, timeperiod=200)
        df["low252"] = df["low"].rolling(252).min()
        df["high252"] = df["high"].rolling(252).max()
        df["dollar20"] = (df["close"] * df["volume"]).rolling(20).mean()
        df["ret126"] = df["close"] / df["close"].shift(126) - 1
        df["eligible"] = (
            (df["close"] >= 5)
            & (df["dollar20"] >= 20_000_000)
            & (df["close"].rolling(252).count() >= 252)
        )
        span5 = (df["high"].rolling(5).max() - df["low"].rolling(5).min()) / df[
            "close"
        ].rolling(5).mean()
        df["contracting"] = (
            (span5.shift(16) > span5.shift(11))
            & (span5.shift(11) > span5.shift(6))
            & (span5.shift(6) > span5.shift(1))
        )
        df["vol_dry"] = (
            df["volume"].shift(1).rolling(5).mean()
            < df["volume"].shift(6).rolling(15).mean()
        )
        df["stop_price"] = 0.995 * df["low"].rolling(5).min()
        df["rs_rank"] = self._cross_section_rank(metadata["pair"], df)
        # 排序回调在 DataProvider 索引推进前执行，缓存信号日收益供其使用
        if not hasattr(self, "_ret126_cache"):
            self._ret126_cache = {}
        self._ret126_cache[metadata["pair"]] = df[["date", "ret126"]].copy()
        return df

    def _cross_section_rank(self, pair: str, df: pd.DataFrame) -> pd.Series:
        returns = {}
        for candidate in self.dp.current_whitelist():
            data = self.dp.get_pair_dataframe(candidate, self.timeframe)
            if data is None or data.empty:
                continue
            # DataProvider 可能补齐缺失日历行（前收盘、零成交量）；
            # 排名必须基于真实交易日，否则 shift(126) 会变成自然日。
            data = data.loc[data["volume"] > 0]
            if data.empty:
                continue
            indexed = data.set_index("date")
            close = indexed["close"]
            ret = self._rank_series(close)
            dollar = (close * indexed["volume"]).rolling(20).mean()
            eligible = (
                (close >= 5)
                & (dollar >= 20_000_000)
                & (close.rolling(252).count() >= 252)
            )
            series = ret.where(eligible)
            # DataProvider 日线可能用 00:00 UTC，原始数据用 05:00 UTC；
            # 统一归一到 UTC 日界，避免同一天出现两行导致排名错位。
            series.index = pd.DatetimeIndex(
                pd.to_datetime(series.index, utc=True)
            ).normalize()
            returns[candidate] = series
        if pair not in returns:
            return pd.Series(index=df.index, dtype=float)
        matrix = pd.DataFrame(returns).sort_index()
        ranks = matrix.rank(axis=1, ascending=False, pct=True)
        # 不同数据源的日线标签可能是 05:00 或 00:00 UTC，用 UTC 日期作为匹配键，
        # 避免按精确时间戳 reindex 得到全空。
        rank_dates = pd.to_datetime(ranks.index, utc=True).date
        rank_map = dict(zip(rank_dates, ranks[pair].to_numpy()))
        df_dates = pd.to_datetime(df["date"], utc=True).dt.date
        aligned = [rank_map.get(day, float("nan")) for day in df_dates]
        return pd.Series(aligned, index=df.index)

    def backtest_entry_priority(self, current_time) -> dict:
        """研究模式入场排序：信号日 126 日收益，降序、代码升序。

        排序回调发生在 DataProvider 索引推进之前，不能读 analyzed 切片；
        使用 populate_indicators 缓存的 ret126，按执行日之前的最后一行取值。
        """
        scores = {}
        cache = getattr(self, "_ret126_cache", {})
        for pair in self.dp.current_whitelist():
            cached = cache.get(pair)
            if cached is None or cached.empty:
                continue
            dates = pd.to_datetime(cached["date"], utc=True).dt.date
            prev = cached[dates < current_time.date()]
            if prev.empty:
                continue
            value = prev.iloc[-1]["ret126"]
            if pd.notna(value):
                scores[pair] = float(value)
        return scores

    def _log_signals(self, df: pd.DataFrame, metadata: dict) -> None:
        """仅在配置信号日志路径时，按信号日写出原生逐日特征。"""
        config = getattr(self, "config", {}) or {}
        path_value = config.get("research_signal_log")
        if not path_value:
            return
        path = Path(path_value)
        path.parent.mkdir(parents=True, exist_ok=True)
        start = pd.Timestamp(config.get("research_signal_log_start", "1900-01-01"))
        columns = [
            column
            for column in ("eligible", "rs_rank", "stop_price", "ret63", "ret126")
            if column in df.columns
        ]
        subset = df.loc[pd.to_datetime(df["date"], utc=True) >= start.tz_localize("UTC")]
        dates = pd.to_datetime(subset["date"], utc=True).dt.strftime("%Y-%m-%d")
        entries = subset["enter_long"].fillna(0).astype(int).tolist()
        exits = subset["exit_long"].fillna(0).astype(int).tolist()
        payload = subset[columns].to_dict("records")
        with path.open("a", encoding="utf-8") as handle:
            for date, entry, exit_, values in zip(dates, entries, exits, payload):
                record = {
                    "pair": metadata["pair"],
                    "date": date,
                    "entry": int(entry),
                    "exit": int(exit_),
                }
                for key, value in values.items():
                    if key == "eligible":
                        record[key] = bool(value) if not pd.isna(value) else False
                    else:
                        record[key] = None if pd.isna(value) else float(value)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        trend = (
            (df["close"] > df["sma50"])
            & (df["sma50"] > df["sma150"])
            & (df["sma150"] > df["sma200"])
            & (df["sma200"] > df["sma200"].shift(21))
        )
        position = (df["close"] >= 1.25 * df["low252"]) & (
            df["close"] >= 0.75 * df["high252"]
        )
        trigger = (df["close"] > df["high"].shift(1).rolling(20).max()) & (
            df["volume"] >= 1.5 * df["volume"].shift(1).rolling(20).mean()
        )
        cond = (
            trend
            & position
            & trigger
            & df["eligible"]
            & df["contracting"]
            & df["vol_dry"]
            & (df["rs_rank"] <= 0.20)
        )
        df.loc[cond, ["enter_long", "enter_tag"]] = (1, "str01")
        return df

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df.loc[df["close"] < df["sma20"], ["exit_long", "exit_tag"]] = (1, "below_sma20")
        self._log_signals(df, metadata)
        return df

    @staticmethod
    def _sessions_between(start, end) -> int:
        calendar = mcal.get_calendar("NYSE")
        schedule = calendar.schedule(start_date=start.date(), end_date=end.date())
        index = pd.DatetimeIndex(schedule.index)
        if index.tz is not None:
            index = index.tz_convert("America/New_York")
        sessions = pd.DatetimeIndex(sorted(set(index.date)))
        start_ts = pd.Timestamp(start.date())
        end_ts = pd.Timestamp(end.date())
        return int(((sessions > start_ts) & (sessions <= end_ts)).sum())

    @staticmethod
    def _round_cent(value: float) -> float:
        from decimal import ROUND_HALF_UP, Decimal

        return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

    def _rank_series(self, close: pd.Series) -> pd.Series:
        """横截面排名分数；STR-02 覆盖为 63 日收益。"""
        return close / close.shift(126) - 1

    def _research_params(self) -> tuple[float, float, float]:
        """费用率、最低费用、单边滑点，与研究配置保持一致。"""
        config = getattr(self, "config", {}) or {}
        pct = float(config.get("research_fee_pct", 0.0005))
        fee_min = float(config.get("research_fee_min", 0.20))
        slip = float(config.get("research_slippage_bps", 5.0)) / 10000.0
        return pct, fee_min, slip

    def _research_diagnostic(self, event: str, **payload) -> None:
        """仅在配置诊断路径时写 JSONL；不改变任何交易判断。"""
        path_value = (getattr(self, "config", {}) or {}).get("research_diagnostic_log")
        if not path_value:
            return
        path = Path(path_value)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"event": event, **payload}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def _signal_row(self, pair: str, current_time):
        """返回信号日（执行日之前）的最后一行分析数据。

        回测中 get_analyzed_dataframe 不包含执行日当天，因此这里只取信号日；
        原始开盘参考价由 confirm_trade_entry 用模型成交价反推。
        """
        analyzed, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if analyzed is None or analyzed.empty:
            return None
        dates = pd.to_datetime(analyzed["date"], utc=True).dt.date
        prev = analyzed[dates < current_time.date()]
        return None if prev.empty else prev.iloc[-1]

    def _signal_stop(self, pair: str, current_time) -> float | None:
        row = self._signal_row(pair, current_time)
        if row is None:
            return None
        value = row["stop_price"]
        return float(value) if pd.notna(value) else None

    def confirm_trade_entry(
        self,
        pair: str,
        order_type: str,
        amount: float,
        rate: float,
        time_in_force: str,
        current_time,
        entry_tag,
        side: str,
        **kwargs,
    ) -> bool:
        signal_row = self._signal_row(pair, current_time)
        session = str(current_time.date())
        if signal_row is None:
            self._research_diagnostic(
                "entry_rejected", pair=pair, session=session, reason="no_signal_row"
            )
            return False
        prev_close = float(signal_row["close"])
        # rate 是施加滑点后的模型成交价；反推原始开盘参考价，
        # 跳空与止损距离都只使用该原始价格。
        _, _, slip = self._research_params()
        open_ref = rate / (1 + slip) if rate > 0 else 0.0
        if open_ref <= 0:
            self._research_diagnostic(
                "entry_rejected", pair=pair, session=session, reason="invalid_open"
            )
            return False

        if open_ref > prev_close * (1 + self.max_gap):
            self._research_diagnostic(
                "entry_rejected",
                pair=pair,
                session=session,
                reason="gap",
                prev_close=prev_close,
                open_ref=open_ref,
                max_gap=self.max_gap,
            )
            return False

        stop = float(signal_row["stop_price"])
        if pd.isna(stop) or stop <= 0 or stop >= open_ref:
            self._research_diagnostic(
                "entry_rejected",
                pair=pair,
                session=session,
                reason="invalid_stop",
                open_ref=open_ref,
                stop=stop,
            )
            return False
        distance = (open_ref - stop) / open_ref
        if not (self.stop_min <= distance <= self.stop_max):
            self._research_diagnostic(
                "entry_rejected",
                pair=pair,
                session=session,
                reason="stop_distance",
                open_ref=open_ref,
                stop=stop,
                distance=distance,
                stop_min=self.stop_min,
                stop_max=self.stop_max,
            )
            return False

        closed = Trade.get_trades_proxy(pair=pair, is_open=False)
        if closed:
            last_close = max(trade.close_date_utc for trade in closed)
            sessions = self._sessions_between(last_close, current_time)
            if sessions < self.cooldown_sessions + 1:
                self._research_diagnostic(
                    "entry_rejected",
                    pair=pair,
                    session=session,
                    reason="cooldown",
                    last_close=str(last_close),
                    sessions_between=sessions,
                )
                return False

        wallet = self._session_equity(current_time)
        used_risk = 0.0
        for trade in Trade.get_open_trades():
            if trade.stop_loss and trade.open_rate:
                used_risk += trade.amount * max(trade.open_rate - trade.stop_loss, 0.0)
        # 计划风险按模型成交价减保护价计算
        new_risk = amount * (rate - stop)
        if used_risk + new_risk > wallet * self.max_total_risk:
            self._research_diagnostic(
                "entry_rejected",
                pair=pair,
                session=session,
                reason="total_risk",
                used_risk=used_risk,
                new_risk=new_risk,
                limit=wallet * self.max_total_risk,
            )
            return False
        return True

    def confirm_trade_exit(
        self, pair, trade, order_type, amount, rate, time_in_force,
        sell_reason, current_time, **kwargs,
    ) -> bool:
        """退出发生前冻结当日权益，避免卖出现金混入开盘预算。"""
        self._session_equity(current_time)
        return True

    def custom_stake_amount(
        self,
        pair: str,
        current_time,
        current_rate: float,
        proposed_stake: float,
        min_stake: float | None,
        max_stake: float,
        leverage: float,
        entry_tag,
        side: str,
        **kwargs,
    ) -> float:
        pct, fee_min, slip = self._research_params()
        session = str(current_time.date())
        stop = self._signal_stop(pair, current_time)
        # 组合预算使用按 session 冻结的上一收盘权益，不用钱包投入本金替代。
        wallet = self._session_equity(current_time)
        if wallet is None or wallet <= 0:
            wallet = self.wallets.get_total_stake_amount()
        if stop is None or stop <= 0:
            self._research_diagnostic(
                "stake_rejected", pair=pair, session=session, reason="no_stop"
            )
            return 0.0
        # current_rate 是原始开盘参考价；模型成交价按研究滑点计算。
        open_ref = current_rate
        exec_price = open_ref * (1 + slip)
        if exec_price <= stop:
            self._research_diagnostic(
                "stake_rejected", pair=pair, session=session, reason="below_stop"
            )
            return 0.0
        risk_per_share = exec_price - stop
        shares_by_risk = wallet * self.risk_per_trade / risk_per_share
        shares_by_cap = wallet * self.max_stock_weight / exec_price
        shares_by_proposed = proposed_stake / exec_price
        shares = math.floor(min(shares_by_risk, shares_by_cap, shares_by_proposed))
        if shares <= 0:
            self._research_diagnostic(
                "stake_rejected",
                pair=pair,
                session=session,
                reason="less_than_one_share",
                exec_price=exec_price,
                stop=stop,
                wallet=wallet,
                proposed_stake=proposed_stake,
            )
            return 0.0

        def budget_for(count: int) -> float:
            notional = count * exec_price
            fee = self._round_cent(max(fee_min, notional * pct))
            # 研究成本补丁把返回值当作含费用预算；多留 1 分避免取整少一股。
            return notional + fee + 0.01

        available_fn = getattr(self.wallets, "get_available_stake_amount", None)
        cash = float(available_fn()) if callable(available_fn) else wallet
        # 钱包只扣持仓本金；把尚未实现的入场费从可用现金中扣除。
        cash = max(0.0, cash - self._open_entry_fees())

        def affordable(limit: float | None) -> int:
            """在预算上限内可负担的最大整数股数，绝不超过当前股数。"""
            if limit is None:
                return shares
            # 先按最低费用估计；百分比费用可能更大，再逐股向下校验。
            count = min(shares, math.floor(max(limit - fee_min, 0.0) / exec_price))
            while count > 0 and budget_for(count) > limit:
                count -= 1
            return max(count, 0)

        # 现金、单股、提议与单笔上限均按含费预算向下缩减，绝不向上抬高仓位。
        shares = min(shares, affordable(wallet * self.max_stock_weight))
        shares = min(shares, affordable(proposed_stake))
        shares = min(shares, affordable(max_stake))
        shares = min(shares, affordable(cash))
        if shares <= 0:
            self._research_diagnostic(
                "stake_rejected",
                pair=pair,
                session=session,
                reason="cash",
                exec_price=exec_price,
                stop=stop,
                wallet=wallet,
                cash=cash,
                max_stake=max_stake,
                proposed_stake=proposed_stake,
            )
            return 0.0
        budget = budget_for(shares)
        # 逐股校验后的理论余额检查；防止费用取整把预算再次推高。
        if budget > cash or (max_stake is not None and budget > max_stake):
            self._research_diagnostic(
                "stake_rejected",
                pair=pair,
                session=session,
                reason="cash_guard",
                exec_price=exec_price,
                wallet=wallet,
                cash=cash,
                max_stake=max_stake,
                budget=budget,
                shares=shares,
            )
            return 0.0
        if min_stake is not None and budget < min_stake:
            self._research_diagnostic(
                "stake_rejected",
                pair=pair,
                session=session,
                reason="min_stake",
                budget=budget,
                min_stake=min_stake,
                shares=shares,
            )
            return 0.0
        self._research_diagnostic(
            "stake_accepted",
            pair=pair,
            session=session,
            shares=shares,
            budget=budget,
            cash=cash,
            max_stake=max_stake,
        )
        return budget

    def custom_stoploss(
        self,
        pair: str,
        trade: Trade,
        current_time,
        current_rate: float,
        current_profit: float,
        after_fill: bool,
        **kwargs,
    ) -> float | None:
        analyzed, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        if analyzed.empty:
            return None
        # 保护价固定取信号日快照，不能读取入场日当天的 stop_price。
        dates = pd.to_datetime(analyzed["date"], utc=True).dt.date
        entry_day = trade.open_date_utc.date()
        past = analyzed[dates < entry_day]
        if past.empty:
            return None
        stop = float(past.iloc[-1]["stop_price"])
        if pd.isna(stop) or stop <= 0:
            return None
        return min(-0.001, stop / current_rate - 1)
