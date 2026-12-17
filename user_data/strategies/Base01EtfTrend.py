"""BASE-01：ETF 趋势风控基准。

规则：
- 只在交易所日历定义的每周最后一个 session 判断；
- 该 ETF 收盘高于 SMA200 时次日开盘持有，低于或等于时次日开盘切换为现金；
- 周末标记来自 NYSE 日历，不依赖行情下一行；日历向区间末尾多取一周。

只用于研究基准，不构成投资建议。
"""

import pandas as pd
import pandas_market_calendars as mcal
import talib.abstract as ta
from freqtrade.strategy import IStrategy


def week_end_sessions(sessions: pd.DatetimeIndex) -> set[pd.Timestamp]:
    """用 NYSE 日历计算每周最后一个 session。

    日历向两端各多取 14 天，避免数据末行恰好是周中时把该行误标为周末。
    """
    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(
        start_date=(sessions.min() - pd.Timedelta(days=14)).date(),
        end_date=(sessions.max() + pd.Timedelta(days=14)).date(),
    )
    index = pd.DatetimeIndex(schedule.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    calendar_sessions = pd.DatetimeIndex(sorted(set(index.date)))
    week = pd.Series(calendar_sessions).dt.to_period("W-SUN")
    ends = pd.Series(calendar_sessions).groupby(week).max()
    return {pd.Timestamp(value) for value in ends}


class Base01EtfTrend(IStrategy):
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

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df["sma200"] = ta.SMA(df, timeperiod=200)

        session = (
            pd.to_datetime(df["date"], utc=True)
            .dt.tz_convert("America/New_York")
            .dt.normalize()
            .dt.tz_localize(None)
        )
        week_ends = week_end_sessions(pd.DatetimeIndex(session))
        df["is_week_end"] = pd.DatetimeIndex(session).isin(week_ends)
        return df

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        cond = dataframe["is_week_end"] & (dataframe["close"] > dataframe["sma200"])
        dataframe.loc[cond, ["enter_long", "enter_tag"]] = (1, "week_end_above_sma200")
        return dataframe

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        cond = dataframe["is_week_end"] & (dataframe["close"] <= dataframe["sma200"])
        dataframe.loc[cond, ["exit_long", "exit_tag"]] = (1, "week_end_below_sma200")
        return dataframe
