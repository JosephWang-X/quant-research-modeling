"""周末探针：只在周六 bar 置入场信号，用于证明回测是否加载被补齐的非交易日。

该策略只用于执行层测试，不用于研究结论。
"""

import pandas as pd
from freqtrade.strategy import IStrategy


class WeekendProbe(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1d"
    can_short = False
    startup_candle_count = 0
    minimal_roi = {"0": 1000.0}
    stoploss = -0.99
    use_custom_stoploss = False
    trailing_stop = False
    process_only_new_candles = True
    position_adjustment_enable = False

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["enter_long"] = 0
        mask = dataframe["date"].dt.dayofweek == 5
        dataframe.loc[mask, ["enter_long", "enter_tag"]] = (1, "saturday_probe")
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["exit_long"] = 0
        return dataframe
