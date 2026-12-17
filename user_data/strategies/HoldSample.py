"""最小持有策略：用于验证回测流程与期末强平，不用于研究结论。"""

import pandas as pd
from freqtrade.strategy import IStrategy


class HoldSample(IStrategy):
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
        if len(dataframe):
            first = dataframe.index[0]
            dataframe.loc[first, ["enter_long", "enter_tag"]] = (1, "hold_first")
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["exit_long"] = 0
        return dataframe
