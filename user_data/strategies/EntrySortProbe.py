"""P05 探针：同日多信号，验证研究模式入场排序接点。仅用于对账。"""

import pandas as pd
from freqtrade.strategy import IStrategy


class EntrySortProbe(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1d"
    can_short = False
    startup_candle_count = 0
    minimal_roi = {"0": 1000.0}
    stoploss = -0.99
    process_only_new_candles = True
    position_adjustment_enable = False

    entry_date = "2024-01-10"

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["enter_long"] = 0
        mask = dataframe["date"].dt.strftime("%Y-%m-%d") == self.entry_date
        dataframe.loc[mask, ["enter_long", "enter_tag"]] = (1, "probe")
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    def backtest_entry_priority(self, current_time) -> dict:
        # 固定分数：名称倒序，与 pairlist 顺序 A..F 相反
        return {pair: float(ord(pair[0])) for pair in self.dp.current_whitelist()}
