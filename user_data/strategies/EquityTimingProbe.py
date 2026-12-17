"""第四轮探针：验证 X3 权益快照与 X2 排序回调的真实时序。仅用于对账。"""

import logging

import pandas as pd
from freqtrade.persistence import Trade

from Str01Breakout import Str01Breakout


logger = logging.getLogger(__name__)


class EquityTimingProbe(Str01Breakout):
    startup_candle_count = 126
    entry_plan = {
        "A/USD": ["2024-01-02"],
        "B/USD": ["2024-01-02"],
        "C/USD": ["2024-01-04"],
    }
    exit_plan = {"A/USD": ["2024-01-04"]}

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df["sma20"] = df["close"].rolling(20).mean()
        df["stop_price"] = 0.995 * df["low"].rolling(5).min()
        df["ret126"] = df["close"] / df["close"].shift(126) - 1
        if not hasattr(self, "_ret126_cache"):
            self._ret126_cache = {}
        self._ret126_cache[metadata["pair"]] = df[["date", "ret126"]].copy()
        return df

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df["enter_long"] = 0
        dates = df["date"].dt.strftime("%Y-%m-%d")
        for day in self.entry_plan.get(metadata["pair"], []):
            df.loc[dates == day, ["enter_long", "enter_tag"]] = (1, "probe")
        return df

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df["exit_long"] = 0
        dates = df["date"].dt.strftime("%Y-%m-%d")
        for day in self.exit_plan.get(metadata["pair"], []):
            df.loc[dates == day, ["exit_long", "exit_tag"]] = (1, "probe_exit")
        return df

    def backtest_entry_priority(self, current_time) -> dict:
        scores = super().backtest_entry_priority(current_time)
        cached = getattr(self, "_ret126_cache", {}).get("A/USD")
        last = None
        if cached is not None and not cached.empty:
            dates = pd.to_datetime(cached["date"], utc=True).dt.date
            prev = cached[dates < current_time.date()]
            last = None if prev.empty else prev.iloc[-1]["date"]
        logger.info("X2_SORT time=%s signal_date=%s", current_time, last)
        return scores

    def confirm_trade_entry(
        self, pair, order_type, amount, rate, time_in_force,
        current_time, entry_tag, side, **kwargs,
    ) -> bool:
        row = self._signal_row(pair, current_time)
        logger.info(
            "CONFIRM %s time=%s row=%s rate=%s amount=%s",
            pair,
            current_time,
            None if row is None else (str(row["date"]), float(row["close"]), float(row["stop_price"])),
            rate,
            amount,
        )
        return super().confirm_trade_entry(
            pair, order_type, amount, rate, time_in_force,
            current_time, entry_tag, side, **kwargs,
        )

    def _signal_row(self, pair, current_time):
        analyzed, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
        logger.info(
            "SIGROW %s shape=%s last=%s today=%s",
            pair,
            None if analyzed is None else analyzed.shape,
            None if analyzed is None or analyzed.empty else analyzed.iloc[-1]["date"],
            current_time.date(),
        )
        return super()._signal_row(pair, current_time)

    def confirm_trade_exit(
        self, pair, trade, order_type, amount, rate, time_in_force,
        sell_reason, current_time, **kwargs,
    ) -> bool:
        logger.info("EXIT_CONFIRM %s time=%s reason=%s", pair, current_time, sell_reason)
        return super().confirm_trade_exit(
            pair, trade, order_type, amount, rate, time_in_force,
            sell_reason, current_time, **kwargs,
        )

    def custom_stake_amount(
        self, pair, current_time, current_rate, proposed_stake,
        min_stake, max_stake, leverage, entry_tag, side, **kwargs,
    ) -> float:
        result = super().custom_stake_amount(
            pair, current_time, current_rate, proposed_stake,
            min_stake, max_stake, leverage, entry_tag, side, **kwargs,
        )
        logger.info(
            "STAKE %s proposed=%s rate=%s min=%s max=%s result=%s stop=%s",
            pair, proposed_stake, current_rate, min_stake, max_stake, result,
            self._signal_stop(pair, current_time),
        )
        return result

    def _session_equity(self, current_time) -> float:
        value = super()._session_equity(current_time)
        logger.info(
            "X3_SNAP time=%s cash=%.2f equity=%.2f positions=%s",
            current_time,
            self.wallets.get_free("USD"),
            value,
            {t.pair: round(float(t.amount), 4) for t in Trade.get_open_trades()},
        )
        return value
