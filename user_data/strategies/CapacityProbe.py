"""第四轮探针：验证日内止损释放容量是否影响同批开盘订单（P06）。仅用于对账。"""

import logging

import pandas as pd

from Str01Breakout import Str01Breakout


logger = logging.getLogger(__name__)


class CapacityProbe(Str01Breakout):
    startup_candle_count = 126
    entry_plan = {"A/USD": ["2024-01-02"], "B/USD": ["2024-01-04"]}

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df["sma20"] = df["close"].rolling(20).mean()
        df["stop_price"] = 0.995 * df["low"].rolling(5).min()
        df["ret126"] = df["close"] / df["close"].shift(126) - 1
        return df

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df["enter_long"] = 0
        dates = df["date"].dt.strftime("%Y-%m-%d")
        for day in self.entry_plan.get(metadata["pair"], []):
            df.loc[dates == day, ["enter_long", "enter_tag"]] = (1, "probe")
        return df

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["exit_long"] = 0
        return dataframe
