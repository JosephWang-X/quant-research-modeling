"""执行层边界策略：在指定日期入场，保护价为入场价的 95%。

用于验证跳空止损的两个场景，不用于研究结论。
"""

import pandas as pd
from freqtrade.strategy import IStrategy


class EdgeCaseStop(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1d"
    can_short = False
    startup_candle_count = 0
    minimal_roi = {"0": 1000.0}
    stoploss = -0.99
    use_custom_stoploss = True
    trailing_stop = False
    process_only_new_candles = True
    position_adjustment_enable = False

    entry_date = "2024-01-02"
    stop_distance = 0.05

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["enter_long"] = 0
        mask = dataframe["date"].dt.strftime("%Y-%m-%d") == self.entry_date
        dataframe.loc[mask, ["enter_long", "enter_tag"]] = (1, "edge_entry")
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    def custom_stoploss(self, pair, trade, current_time, current_rate,
                        current_profit, after_fill, **kwargs) -> float | None:
        # 绝对保护价固定为成交价的 95%，再换算成相对当前价的比率
        stop_price = trade.open_rate * (1 - self.stop_distance)
        return stop_price / current_rate - 1
