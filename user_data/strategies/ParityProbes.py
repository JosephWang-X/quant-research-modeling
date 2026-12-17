"""E021A 第五轮共享信号探针。

仅用于平台对账与调度阶段验证，不用于策略收益结论。
原生侧由这些探针按日期注入与辅助引擎相同的信号快照；
保护位仍由数据 low 的 0.995×5 日最低值计算，确保两边输入一致。
"""

from __future__ import annotations

import pandas as pd

from EntrySortProbe import EntrySortProbe
from Str01Breakout import Str01Breakout


class PlanProbeMixin:
    """按日期计划注入入场/退出信号，并提供固定排序分数。"""

    entry_plan: dict[str, list[str]] = {}
    exit_plan: dict[str, list[str]] = {}
    priority: dict[str, float] = {}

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
        return {
            pair: float(self.priority.get(pair, 0.0))
            for pair in self.dp.current_whitelist()
        }


class ParityProbeBase(PlanProbeMixin, Str01Breakout):
    """带固定保护位的探针基类；startup 只需覆盖信号所需窗口。"""

    startup_candle_count = 126

    def populate_indicators(self, dataframe: pd.DataFrame, metadata: dict) -> pd.DataFrame:
        df = dataframe
        df["sma20"] = df["close"].rolling(20).mean()
        df["stop_price"] = 0.995 * df["low"].rolling(5).min()
        df["ret126"] = df["close"] / df["close"].shift(126) - 1
        if not hasattr(self, "_ret126_cache"):
            self._ret126_cache = {}
        self._ret126_cache[metadata["pair"]] = df[["date", "ret126"]].copy()
        return df


class P01GapProbe(ParityProbeBase):
    entry_plan = {"A/USD": ["2023-12-29"]}


class P02BudgetProbe(ParityProbeBase):
    entry_plan = {"A/USD": ["2024-01-02"]}


class P03TrendExitProbe(ParityProbeBase):
    entry_plan = {"A/USD": ["2024-01-02"]}
    exit_plan = {"A/USD": ["2024-01-04"]}


class P04GapStopProbe(ParityProbeBase):
    entry_plan = {"A/USD": ["2024-01-02"]}


class P06CapacityProbe(ParityProbeBase):
    entry_plan = {"A/USD": ["2024-01-02"], "B/USD": ["2024-01-04"]}


class P06CashProbe(P06CapacityProbe):
    """现金不足变体：仅探针覆盖仓位参数，使 A 占用几乎全部现金。"""

    risk_per_trade = 1.0
    max_stock_weight = 1.0
    max_total_risk = 1.0


class P02CashBoundaryProbe(P06CashProbe):
    """现金仅差手续费的临界样例：A 占用后，B 只能按 80 股成交。

    仅覆盖仓位参数以便在 10 万账户内复现现金边界；风险阈值仍由探针
    显式声明，不改变 STR-01 默认参数。
    """

    entry_plan = {"A/USD": ["2024-01-02"], "B/USD": ["2024-01-04"]}


class X3EquityProbe(ParityProbeBase):
    entry_plan = {
        "A/USD": ["2024-01-02"],
        "B/USD": ["2024-01-02"],
        "C/USD": ["2024-01-04"],
    }
    exit_plan = {"A/USD": ["2024-01-04"]}


class P08TerminalProbe(ParityProbeBase):
    entry_plan = {
        "A/USD": ["2024-01-02"],
        "B/USD": ["2024-01-02"],
        "C/USD": ["2024-01-09"],
    }


class P09PendingExitProbe(ParityProbeBase):
    entry_plan = {"A/USD": ["2024-01-02", "2024-01-05"]}
    exit_plan = {"A/USD": ["2024-01-04"]}


class P07CooldownProbe(ParityProbeBase):
    entry_plan = {"A/USD": ["2024-01-02", "2024-01-11", "2024-01-12"]}
    exit_plan = {"A/USD": ["2024-01-04"]}


class P05SortProbe(PlanProbeMixin, EntrySortProbe):
    # 与其余组合探针一致，确保计分首日已有上一 session，避免零预热丢失空仓日。
    startup_candle_count = 126
    """同日多退出与六信号排序；排序分数含同分（E/F），按代码升序。"""

    entry_plan = {
        "A/USD": ["2024-01-05"],
        "B/USD": ["2024-01-05"],
        "C/USD": ["2024-01-09"],
        "D/USD": ["2024-01-09"],
        "E/USD": ["2024-01-09"],
        "F/USD": ["2024-01-09"],
        "G/USD": ["2024-01-09"],
        "H/USD": ["2024-01-09"],
    }
    exit_plan = {"A/USD": ["2024-01-09"], "B/USD": ["2024-01-09"]}
    priority = {
        "A/USD": 0.0,
        "B/USD": 0.0,
        "C/USD": 10.0,
        "D/USD": 20.0,
        "E/USD": 40.0,
        "F/USD": 40.0,
        "G/USD": 50.0,
        "H/USD": 60.0,
    }
