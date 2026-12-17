"""STR-02 的 Freqtrade 原生研究接线（EMA 回踩）。

执行管线复用 Str01Breakout：前收盘权益快照、现金/风险预算、整数股、
冷却、固定保护位、X4 隔离调度与终端规则均不复制。仅特征与信号独立实现：

- EMA9 > EMA21 > EMA50，且收盘在 EMA50 上方；
- 最近 3 日至少一次触及 1.01×EMA21，且最近 3 日收盘均在 EMA50 上方；
- 最近 3 日均量低于前 20 日均量（缩量）；
- 收盘高于昨日最高价且高于 EMA9（收盘转强）；
- 63 日收益为正，合格池内 63 日收益排名前 20%；
- 保护价 0.995×最近 3 日最低，止损距离 1%–5%；
- 收盘跌破 EMA9 后下一开盘退出；组合排序仍用 126 日收益。
"""

from __future__ import annotations

import pandas as pd

from Str01Breakout import Str01Breakout


class Str02Pullback(Str01Breakout):
    timeframe = "1d"
    stop_min = 0.01
    stop_max = 0.05

    def _rank_series(self, close: pd.Series) -> pd.Series:
        """STR-02 的合格池排名使用 63 日收益。"""
        return close / close.shift(63) - 1

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        close, high, low, volume = df["close"], df["high"], df["low"], df["volume"]
        df["ema9"] = close.ewm(span=9, adjust=False).mean()
        df["ema21"] = close.ewm(span=21, adjust=False).mean()
        df["ema50"] = close.ewm(span=50, adjust=False).mean()
        df["dollar20"] = (close * volume).rolling(20).mean()
        df["eligible"] = (
            (close >= 5)
            & (df["dollar20"] >= 20_000_000)
            & (close.rolling(252).count() >= 252)
        )
        df["ret63"] = close / close.shift(63) - 1
        df["ret126"] = close / close.shift(126) - 1
        df["touched"] = (low <= 1.01 * df["ema21"]).rolling(3).max().fillna(0).astype(bool)
        df["three_above"] = (close > df["ema50"]).rolling(3).sum().eq(3)
        df["vol_dry"] = volume.rolling(3).mean() < volume.shift(3).rolling(20).mean()
        df["confirm"] = (close > high.shift(1)) & (close > df["ema9"])
        df["strong"] = (df["ret63"] > 0) & df["eligible"]
        df["stop_price"] = 0.995 * low.rolling(3).min()
        df["rs_rank"] = self._cross_section_rank(metadata["pair"], df)
        # 排序回调发生在 DataProvider 索引推进前，缓存信号日收益供其使用。
        if not hasattr(self, "_ret126_cache"):
            self._ret126_cache = {}
        self._ret126_cache[metadata["pair"]] = df[["date", "ret126"]].copy()
        return df

    def populate_entry_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        cond = (
            df["strong"]
            & (df["ema9"] > df["ema21"])
            & (df["ema21"] > df["ema50"])
            & (df["close"] > df["ema50"])
            & df["touched"]
            & df["three_above"]
            & df["vol_dry"]
            & df["confirm"]
            & (df["rs_rank"] <= 0.20)
        )
        df.loc[cond, ["enter_long", "enter_tag"]] = (1, "str02")
        return df

    def populate_exit_trend(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df.loc[df["close"] < df["ema9"], ["exit_long", "exit_tag"]] = (1, "below_ema9")
        self._log_signals(df, metadata)
        return df
