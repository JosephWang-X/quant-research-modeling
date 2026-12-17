"""入场跳空探针：信号后开盘跳空超过 3% 时拒绝入场。

只用于执行层测试，不用于研究结论。
"""

import pandas as pd
from freqtrade.strategy import IStrategy


class GapFilterWarmProbe(IStrategy):
    INTERFACE_VERSION = 3
    timeframe = "1d"
    can_short = False
    startup_candle_count = 200
    minimal_roi = {"0": 1000.0}
    stoploss = -0.99
    use_custom_stoploss = False
    trailing_stop = False
    process_only_new_candles = True
    position_adjustment_enable = False

    entry_date = "2024-01-02"
    max_gap = 0.03

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        return dataframe

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["enter_long"] = 0
        mask = dataframe["date"].dt.strftime("%Y-%m-%d") == self.entry_date
        dataframe.loc[mask, ["enter_long", "enter_tag"]] = (1, "gap_probe")
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        dataframe["exit_long"] = 0
        return dataframe

    def confirm_trade_entry(self, pair, order_type, amount, rate, time_in_force,
                            current_time, entry_tag, side, **kwargs) -> bool:
        df = self.dp.get_pair_dataframe(pair, self.timeframe)
        past = df[df["date"] < current_time]
        if past.empty:
            return False
        prev_close = float(past.iloc[-1]["close"])
        if rate > prev_close * (1 + self.max_gap):
            return False
        return True


class GapFilterWarmProbeNoFilter(GapFilterWarmProbe):
    """对照：关闭跳空过滤，用于证明信号确实存在。"""

    max_gap = 1.0

