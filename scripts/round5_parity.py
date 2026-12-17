"""E021A 第五轮：构建共享信号样例，跑原生回测与辅助引擎并输出差异表。

本脚本只读本地合成行情，不访问账户或网络。
用法：
    /c/Windows/miniconda3/python.exe scripts/round5_parity.py
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path
from uuid import uuid4

# 指定 Python 为 miniconda 时，显式加入项目现有 venv 依赖，不安装新包。
ROOT = Path(__file__).resolve().parents[1]
_VENV_SITE = ROOT / ".venv" / "Lib" / "site-packages"
if _VENV_SITE.is_dir() and str(_VENV_SITE) not in sys.path:
    sys.path.insert(0, str(_VENV_SITE))

import pandas as pd  # noqa: E402
import pandas_market_calendars as mcal  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import strategy_engine as eng  # noqa: E402

RESULTS_BASE = (ROOT / "user_data" / "backtest_results").resolve()
_ACTIVE_RUN_ROOT: Path | None = None


def set_run_root(path: Path | str | None = None, label: str = "cc_e021a_runs") -> Path:
    """为本次运行设置唯一输出根目录；测试与正式实验必须各自调用。

    新路径必须位于项目已忽略的 user_data/backtest_results 内，且本函数
    不创建、不删除任何目录，只记录隔离根目录。
    """
    global _ACTIVE_RUN_ROOT
    if path is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = RESULTS_BASE / label / f"run_{stamp}_{uuid4().hex[:8]}"
    resolved = Path(path).expanduser().resolve()
    if resolved != RESULTS_BASE and RESULTS_BASE not in resolved.parents:
        raise ValueError(f"运行目录必须位于 {RESULTS_BASE} 内: {resolved}")
    _ACTIVE_RUN_ROOT = resolved
    return resolved


def run_root() -> Path:
    """返回当前运行根目录；未显式设置时生成一次性唯一目录。"""
    if _ACTIVE_RUN_ROOT is None:
        return set_run_root()
    return _ACTIVE_RUN_ROOT


def run_paths() -> dict[str, Path]:
    root = run_root()
    return {
        "root": root,
        "data": root / "data",
        "configs": root / "configs",
        "results": root / "results",
        "session_logs": root / "session_logs",
        "diagnostics": root / "diagnostics",
    }


def nyse_sessions(start: str, end: str) -> list[pd.Timestamp]:
    cal = mcal.get_calendar("NYSE")
    schedule = cal.schedule(start_date=start, end_date=end)
    index = pd.DatetimeIndex(schedule.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    return [pd.Timestamp(d) for d in sorted(set(index.date))]


def make_frame(
    sessions: list[pd.Timestamp],
    low: float,
    overrides: dict[str, dict] | None = None,
) -> pd.DataFrame:
    rows = []
    for session in sessions:
        key = str(session.date())
        bar = {"open": 100.0, "high": 101.0, "low": low, "close": 100.0, "volume": 1_000_000.0}
        if overrides and key in overrides:
            bar.update(overrides[key])
        rows.append(
            {
                "date": session.tz_localize("America/New_York").tz_convert("UTC"),
                **bar,
            }
        )
    return pd.DataFrame(rows)


def write_case_data(case: dict) -> Path:
    paths = run_paths()
    case_dir = paths["data"] / case["name"]
    if case_dir.exists():
        # 运行根目录已隔离；同名目录说明本次运行内部冲突，不能删除重来。
        raise FileExistsError(f"本次运行已存在数据目录: {case_dir}")
    case_dir.mkdir(parents=True)
    sessions = nyse_sessions("2023-01-03", case["end"])
    for symbol in case["symbols"]:
        frame = make_frame(sessions, case["base_low"], case.get("overrides", {}).get(symbol))
        if case.get("truncate", {}).get(symbol):
            cutoff = pd.Timestamp(case["truncate"][symbol]).tz_localize("America/New_York")
            frame = frame[frame["date"] < cutoff.tz_convert("UTC")]
        filename = f"{symbol.replace('/', '_')}-1d.feather"
        frame.to_feather(case_dir / filename)
    return case_dir


def write_config(case: dict, data_dir: Path) -> Path:
    # 配置值使用相对路径：Freqtrade 以本机默认编码读取 JSON，
    # 含中文的项目绝对路径会被解码成错误目录。
    paths = run_paths()
    log_path = paths["session_logs"] / f"{case['name']}.json"
    log_rel = log_path.relative_to(ROOT).as_posix()
    cfg = {
        "research_session_scheduler": True,
        "research_session_log": log_rel,
        "max_open_trades": case.get("max_open_trades", 5),
        "exchange": {"pair_whitelist": case.get("pairlist", case["symbols"])},
    }
    if "stake_amount" in case:
        cfg["stake_amount"] = case["stake_amount"]
    if case.get("diagnostic"):
        diag = paths["diagnostics"] / f"{case['name']}.jsonl"
        cfg["research_diagnostic_log"] = diag.relative_to(ROOT).as_posix()
    cfg.update(case.get("config_extra", {}))
    path = paths["configs"] / f"{case['name']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def run_native(case: dict, data_dir: Path, config: Path) -> dict:
    paths = run_paths()
    out_dir = paths["results"] / case["name"]
    if out_dir.exists():
        raise FileExistsError(f"本次运行已存在结果目录: {out_dir}")
    out_dir.mkdir(parents=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FREQTRADE__")}
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [
        str(ROOT / ".venv" / "Scripts" / "freqtrade.exe"),
        "backtesting",
        "--config",
        str(ROOT / "user_data" / "configs" / "base.json"),
        "--config",
        str(config),
        "--strategy",
        case["strategy"],
        "--datadir",
        str(data_dir),
        "--timerange",
        case["timerange"],
        "--export",
        "trades",
        "--backtest-directory",
        str(out_dir),
        "--cache",
        "none",
    ]
    proc = subprocess.run(
        cmd,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    (out_dir / f"{case['name']}.log").write_text(
        proc.stdout + "\n---STDERR---\n" + proc.stderr, encoding="utf-8"
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{case['name']} 原生回测失败，退出码 {proc.returncode}\n"
            + (proc.stdout + proc.stderr)[-3000:]
        )
    zips = sorted(out_dir.glob("*.zip"))
    if len(zips) != 1:
        raise RuntimeError(f"{case['name']} 期望 1 个 ZIP，实际 {zips}")
    with zipfile.ZipFile(zips[0]) as archive:
        name = [n for n in archive.namelist() if n.endswith(".json") and "config" not in n][0]
        payload = json.loads(archive.read(name))
    stats = payload["strategy"][case["strategy"]]
    session_log = paths["session_logs"] / f"{case['name']}.json"
    sessions = (
        json.loads(session_log.read_text(encoding="utf-8")) if session_log.exists() else {}
    )
    return {
        "zip": str(zips[0]),
        "zip_sha256": sha256(zips[0]),
        "session_log_path": str(session_log),
        "session_log_sha256": sha256(session_log) if session_log.exists() else None,
        "final_balance": stats.get("final_balance"),
        "total_trades": stats.get("total_trades"),
        "trades": stats.get("trades", []),
        "sessions": sessions.get("sessions", []),
        "terminal_uncleared": sessions.get("terminal_uncleared", {}),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def engine_features(
    frame: pd.DataFrame,
    entry_days: list[str],
    exit_days: list[str],
    sort_ret: float = 0.0,
) -> pd.DataFrame:
    df = frame.copy()
    dates = df.index.strftime("%Y-%m-%d")
    df["entry_signal"] = dates.isin(entry_days)
    df["exit_signal"] = dates.isin(exit_days)
    df["stop_price"] = 0.995 * df["low"].rolling(5).min()
    df["eligible"] = True
    df["rs_rank"] = 0.10
    df["ret126"] = sort_ret
    df["rank_ret"] = sort_ret
    df["sort_ret"] = sort_ret
    df["sma20"] = df["close"].rolling(20).mean()
    return df


def run_engine(case: dict, data_dir: Path) -> dict:
    start = pd.Timestamp(case["engine_start"])
    end = pd.Timestamp(case["engine_end"])
    frames = eng.load_frames(data_dir, case["symbols"], start, end)
    features = {}
    for symbol, frame in frames.items():
        spec = case["signals"][symbol]
        features[symbol] = engine_features(
            frame, spec.get("entry", []), spec.get("exit", []), spec.get("sort", 0.0)
        )
    rules = eng.PortfolioRules(**case.get("rules", {}))
    config = eng.StrategyConfig(name=case["strategy"], rules=rules)
    original_compute = eng.compute_features
    original_rank = eng.add_cross_sectional_rank
    for symbol, frame in frames.items():
        frame.attrs["symbol"] = symbol
    eng.compute_features = lambda df, _config: features[df.attrs["symbol"]].copy()
    eng.add_cross_sectional_rank = lambda _features: None
    try:
        result = eng.run(
            frames,
            config,
            start,
            end,
            initial_cash=case.get("initial_cash", 100000.0),
            terminal_liquidate=True,
        )
    finally:
        eng.compute_features = original_compute
        eng.add_cross_sectional_rank = original_rank
    return result


def research_fee(notional: float) -> float:
    """与研究成本模型一致：max(0.20, 成交额×0.05%)，四舍五入到分。"""
    from decimal import ROUND_HALF_UP, Decimal

    value = max(0.20, notional * 0.0005)
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def native_orders(native: dict) -> list[dict]:
    """从调度器会话快照读取全部原生订单，包含未清算持仓的入场。"""
    orders = []
    for record in native["sessions"]:
        for entry in record["entries"]:
            orders.append(
                {
                    "session": record["session"],
                    "symbol": entry["pair"],
                    "side": "buy",
                    "shares": float(entry["amount"]),
                    "price": float(entry["price"]),
                    "fee": round(float(entry["stake"]) * float(entry["fee_open"]), 2),
                    "reason": "entry",
                }
            )
        for exit_ in record["opening_exits"] + record["intraday_stops"]:
            orders.append(
                {
                    "session": record["session"],
                    "symbol": exit_["pair"],
                    "side": "sell",
                    "shares": float(exit_["amount"]),
                    "price": float(exit_["price"]),
                    "fee": research_fee(float(exit_["amount"]) * float(exit_["price"])),
                    "reason": exit_["reason"],
                }
            )
    orders.sort(key=lambda o: (o["session"], o["symbol"], o["side"]))
    return orders


def engine_orders(orders: list[dict]) -> list[dict]:
    normalized = []
    for order in orders:
        normalized.append(
            {
                "session": order["session"],
                "symbol": order["symbol"],
                "side": order["side"],
                "shares": float(order["shares"]),
                "price": float(order["price"]),
                "fee": round(float(order["fee"]), 2),
                "reason": "entry" if order["side"] == "buy" else order["reason"],
            }
        )
    normalized.sort(key=lambda o: (o["session"], o["symbol"], o["side"]))
    return normalized


def order_signature(orders: list[dict]) -> list[tuple]:
    return [
        (o["session"], o["symbol"], o["side"], round(o["shares"], 6), round(o["price"], 6), o["reason"])
        for o in orders
    ]


def orders_equivalent(
    native: list[dict], engine: list[dict], price_tol: float = 0.011, fee_tol: float = 0.011
) -> bool:
    """逐单比较；价格允许一个 tick、费用允许一分钱的模型取整差异。"""
    if len(native) != len(engine):
        return False
    for left, right in zip(native, engine):
        if (left["session"], left["symbol"], left["side"], left["reason"]) != (
            right["session"],
            right["symbol"],
            right["side"],
            right["reason"],
        ):
            return False
        if abs(float(left["shares"]) - float(right["shares"])) > 1e-9:
            return False
        if abs(float(left["price"]) - float(right["price"])) > price_tol:
            return False
        if abs(float(left["fee"]) - float(right["fee"])) > fee_tol:
            return False
    return True


def max_order_diff(native: list[dict], engine: list[dict]) -> tuple[float, float]:
    if len(native) != len(engine):
        return float("nan"), float("nan")
    price_diff = max(
        (abs(float(a["price"]) - float(b["price"])) for a, b in zip(native, engine)),
        default=0.0,
    )
    fee_diff = max(
        (abs(float(a["fee"]) - float(b["fee"])) for a, b in zip(native, engine)),
        default=0.0,
    )
    return price_diff, fee_diff


def build_cases() -> list[dict]:
    cases = []

    def add(**kwargs):
        kwargs.setdefault("max_open_trades", 1)
        kwargs.setdefault("timerange", "20240102-20240110")
        kwargs["engine_start"] = kwargs.get("engine_start", "2024-01-02")
        kwargs["engine_end"] = kwargs.get("engine_end", "2024-01-10")
        cases.append(kwargs)

    add(
        name="p01_gap_104",
        strategy="P01GapProbe",
        symbols=["A/USD"],
        end="2024-01-03",
        base_low=97.4874374374,
        overrides={"A/USD": {"2024-01-02": {"open": 104.0, "high": 105.0, "close": 100.0}}},
        timerange="20240102-20240104",
        engine_end="2024-01-04",
        signals={"A/USD": {"entry": ["2023-12-29"]}},
    )
    add(
        name="p01_gap_102",
        strategy="P01GapProbe",
        symbols=["A/USD"],
        end="2024-01-03",
        base_low=97.4874374374,
        overrides={"A/USD": {"2024-01-02": {"open": 102.0, "high": 103.0, "close": 100.0}}},
        timerange="20240102-20240104",
        engine_end="2024-01-04",
        signals={"A/USD": {"entry": ["2023-12-29"]}},
    )
    add(
        name="p02_budget",
        strategy="P02BudgetProbe",
        symbols=["A/USD"],
        end="2024-01-09",
        base_low=97.4874374374,
        timerange="20240102-20240110",
        signals={"A/USD": {"entry": ["2024-01-02"]}},
    )
    add(
        name="p02_cash_boundary",
        strategy="P02CashBoundaryProbe",
        symbols=["A/USD", "B/USD"],
        end="2024-01-09",
        base_low=98.0,
        overrides={
            "A/USD": {"2024-01-03": {"open": 100.0001, "high": 101.0, "low": 98.0, "close": 100.0}}
        },
        timerange="20240102-20240110",
        max_open_trades=2,
        stake_amount=91894,
        config_extra={
            "amend_last_stake_amount": True,
            "last_stake_amount_min_ratio": 0.01,
        },
        diagnostic=True,
        rules={
            "risk_per_trade": 1.0,
            "max_stock_weight": 1.0,
            "max_total_risk": 1.0,
            "max_positions": 2,
            "max_entry_stake": 91894.0,
        },
        signals={
            "A/USD": {"entry": ["2024-01-02"]},
            "B/USD": {"entry": ["2024-01-04"]},
        },
    )
    add(
        name="p03_trend",
        strategy="P03TrendExitProbe",
        symbols=["A/USD"],
        end="2024-01-09",
        base_low=97.4874374374,
        overrides={
            "A/USD": {"2024-01-05": {"open": 100.0, "high": 101.0, "low": 96.0, "close": 100.0}}
        },
        timerange="20240102-20240110",
        signals={"A/USD": {"entry": ["2024-01-02"], "exit": ["2024-01-04"]}},
    )
    add(
        name="p04_gapstop",
        strategy="P04GapStopProbe",
        symbols=["A/USD"],
        end="2024-01-09",
        base_low=95.4773869347,
        overrides={
            "A/USD": {"2024-01-04": {"open": 90.0, "high": 98.0, "low": 88.0, "close": 91.0}}
        },
        timerange="20240102-20240110",
        signals={"A/USD": {"entry": ["2024-01-02"]}},
    )
    capacity_overrides = {
        "A/USD": {"2024-01-05": {"open": 100.0, "high": 101.0, "low": 96.0, "close": 99.0}}
    }
    for suffix, pairlist in (("ab", ["A/USD", "B/USD"]), ("ba", ["B/USD", "A/USD"])):
        add(
            name=f"p06_capacity_{suffix}",
            strategy="P06CapacityProbe",
            symbols=["A/USD", "B/USD"],
            pairlist=pairlist,
            end="2024-01-09",
            base_low=98.0,
            overrides=capacity_overrides,
            timerange="20240102-20240110",
            rules={"max_positions": 1},
            signals={
                "A/USD": {"entry": ["2024-01-02"]},
                "B/USD": {"entry": ["2024-01-04"]},
            },
        )
        add(
            name=f"p06_cash_{suffix}",
            strategy="P06CashProbe",
            symbols=["A/USD", "B/USD"],
            pairlist=pairlist,
            end="2024-01-09",
            base_low=98.0,
            overrides=capacity_overrides,
            timerange="20240102-20240110",
            max_open_trades=2,
            stake_amount=100000,
            rules={
                "risk_per_trade": 1.0,
                "max_stock_weight": 1.0,
                "max_total_risk": 1.0,
                "max_positions": 2,
            },
            signals={
                "A/USD": {"entry": ["2024-01-02"]},
                "B/USD": {"entry": ["2024-01-04"]},
            },
        )

    x3_overrides = {
        "A/USD": {
            "2024-01-04": {"open": 119.0, "high": 121.0, "low": 98.0, "close": 120.0},
            "2024-01-05": {"open": 105.0, "high": 111.0, "low": 104.0, "close": 110.0},
        },
        "B/USD": {
            "2024-01-04": {"open": 119.0, "high": 121.0, "low": 98.0, "close": 120.0},
            "2024-01-05": {"open": 120.0, "high": 121.0, "low": 118.0, "close": 120.0},
        },
        "C/USD": {"2024-01-05": {"open": 100.0, "high": 101.0, "low": 99.0, "close": 101.0}},
    }
    x3_signals = {
        "A/USD": {"entry": ["2024-01-02"], "exit": ["2024-01-04"]},
        "B/USD": {"entry": ["2024-01-02"]},
        "C/USD": {"entry": ["2024-01-04"]},
    }
    add(
        name="x3_base",
        strategy="X3EquityProbe",
        symbols=["A/USD", "B/USD", "C/USD"],
        end="2024-01-09",
        base_low=98.0,
        overrides=x3_overrides,
        timerange="20240102-20240110",
        max_open_trades=3,
        rules={"max_positions": 3},
        signals=x3_signals,
    )
    exec_close = json.loads(json.dumps(x3_overrides))
    for symbol in exec_close:
        exec_close[symbol]["2024-01-05"] = {
            "open": x3_overrides[symbol]["2024-01-05"]["open"],
            "high": 131.0,
            "low": x3_overrides[symbol]["2024-01-05"]["low"],
            "close": 130.0,
        }
    add(
        name="x3_exec_close",
        strategy="X3EquityProbe",
        symbols=["A/USD", "B/USD", "C/USD"],
        end="2024-01-09",
        base_low=98.0,
        overrides=exec_close,
        timerange="20240102-20240110",
        max_open_trades=3,
        rules={"max_positions": 3},
        signals=x3_signals,
    )
    prev_close = json.loads(json.dumps(x3_overrides))
    for symbol in ("A/USD", "B/USD"):
        prev_close[symbol]["2024-01-04"] = {
            "open": 149.0,
            "high": 151.0,
            "low": 98.0,
            "close": 150.0,
        }
    add(
        name="x3_prev_close",
        strategy="X3EquityProbe",
        symbols=["A/USD", "B/USD", "C/USD"],
        end="2024-01-09",
        base_low=98.0,
        overrides=prev_close,
        timerange="20240102-20240110",
        max_open_trades=3,
        rules={"max_positions": 3},
        signals=x3_signals,
    )

    add(
        name="p08_terminal",
        strategy="P08TerminalProbe",
        symbols=["A/USD", "B/USD", "C/USD"],
        end="2024-01-10",
        base_low=98.0,
        overrides={
            "A/USD": {"2024-01-10": {"open": 100.0, "high": 101.0, "low": 96.0, "close": 99.0}},
            "C/USD": {"2024-01-10": {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0}},
        },
        truncate={"B/USD": "2024-01-10"},
        timerange="20240102-20240111",
        engine_end="2024-01-11",
        max_open_trades=3,
        rules={"max_positions": 3},
        signals={
            "A/USD": {"entry": ["2024-01-02"]},
            "B/USD": {"entry": ["2024-01-02"]},
            "C/USD": {"entry": ["2024-01-09"]},
        },
    )
    add(
        name="p09_pending",
        strategy="P09PendingExitProbe",
        symbols=["A/USD"],
        end="2024-01-09",
        base_low=98.0,
        overrides={
            "A/USD": {
                "2024-01-05": {
                    "open": float("nan"),
                    "high": 101.0,
                    "low": 98.0,
                    "close": 100.0,
                }
            }
        },
        timerange="20240102-20240110",
        signals={"A/USD": {"entry": ["2024-01-02", "2024-01-05"], "exit": ["2024-01-04"]}},
    )
    add(
        name="p07_cooldown",
        strategy="P07CooldownProbe",
        symbols=["A/USD"],
        end="2024-01-17",
        base_low=98.0,
        timerange="20240102-20240118",
        engine_end="2024-01-18",
        signals={"A/USD": {"entry": ["2024-01-02", "2024-01-11", "2024-01-12"], "exit": ["2024-01-04"]}},
    )
    p05_signals = {
        "A/USD": {"entry": ["2024-01-05"], "exit": ["2024-01-09"], "sort": 0.0},
        "B/USD": {"entry": ["2024-01-05"], "exit": ["2024-01-09"], "sort": 0.0},
        "C/USD": {"entry": ["2024-01-09"], "sort": 10.0},
        "D/USD": {"entry": ["2024-01-09"], "sort": 20.0},
        "E/USD": {"entry": ["2024-01-09"], "sort": 40.0},
        "F/USD": {"entry": ["2024-01-09"], "sort": 40.0},
        "G/USD": {"entry": ["2024-01-09"], "sort": 50.0},
        "H/USD": {"entry": ["2024-01-09"], "sort": 60.0},
    }
    for suffix, pairlist in (
        ("ab", [f"{s}/USD" for s in "ABCDEFGH"]),
        ("ha", [f"{s}/USD" for s in "HGFEDCBA"]),
    ):
        add(
            name=f"p05_{suffix}",
            strategy="P05SortProbe",
            symbols=[f"{s}/USD" for s in "ABCDEFGH"],
            pairlist=pairlist,
            end="2024-01-11",
            base_low=99.0,
            timerange="20240102-20240112",
            engine_end="2024-01-12",
            max_open_trades=5,
            rules={
                "max_positions": 5,
                "max_stock_weight": 0.2,
                "risk_per_trade": 1.0,
                "max_total_risk": 1.0,
            },
            signals=p05_signals,
        )
    return cases


def run_old_path_p06() -> dict:
    """关闭调度器复现 X4 旧路径：A 日内止损后 B 同日入场。"""
    case = next(c for c in build_cases() if c["name"] == "p06_capacity_ab").copy()
    case["name"] = "old_p06_capacity_ab"
    data_dir = write_case_data(case)
    config = write_config(case, data_dir)
    payload = json.loads(config.read_text(encoding="utf-8"))
    payload["research_session_scheduler"] = False
    payload.pop("research_session_log", None)
    config.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    native = run_native(case, data_dir, config)
    return {
        "zip": native["zip"],
        "zip_sha256": native["zip_sha256"],
        "trades": native["trades"],
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", default=None, help="本次运行唯一输出根目录")
    parser.add_argument("--label", default="cc_e021a_runs")
    args = parser.parse_args()
    out_root = set_run_root(args.run_root, args.label)
    for key in ("data", "configs", "results", "session_logs", "diagnostics"):
        run_paths()[key].mkdir(parents=True, exist_ok=True)
    print(f"[run-root] {out_root}", flush=True)
    cases = build_cases()
    old_path = run_old_path_p06()
    (out_root / "old_path_p06.json").write_text(
        json.dumps(old_path, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    rows = []
    order_rows = []
    case_results = {}
    for case in cases:
        print(f"[case] {case['name']}", flush=True)
        data_dir = write_case_data(case)
        config = write_config(case, data_dir)
        native = run_native(case, data_dir, config)
        engine = run_engine(case, data_dir)
        n_orders = native_orders(native)
        e_orders = engine_orders(engine["orders"])
        exact_match = order_signature(n_orders) == order_signature(e_orders)
        signature_match = orders_equivalent(n_orders, e_orders)
        price_diff, fee_diff = max_order_diff(n_orders, e_orders)
        last_session = native["sessions"][-1] if native["sessions"] else {}
        case_results[case["name"]] = {
            "strategy": case["strategy"],
            "timerange": case["timerange"],
            "pairlist": case.get("pairlist", case["symbols"]),
            "native": native,
            "engine": engine,
            "native_orders": n_orders,
            "engine_orders": e_orders,
            "orders_match": signature_match,
            "orders_match_exact": exact_match,
            "max_price_diff": price_diff,
            "max_fee_diff": fee_diff,
            "native_research_equity": last_session.get("equity_after"),
            "native_research_cash": last_session.get("cash_after"),
        }
        for impl, orders in (("native", n_orders), ("engine", e_orders)):
            for order in orders:
                order_rows.append({"case": case["name"], "impl": impl, **order})
        rows.append(
            {
                "case": case["name"],
                "strategy": case["strategy"],
                "native_trades": native["total_trades"],
                "engine_trades": engine["metrics"]["trades"],
                "native_final_balance": native["final_balance"],
                "native_research_equity": last_session.get("equity_after"),
                "native_research_cash": last_session.get("cash_after"),
                "engine_final_value": engine["metrics"]["final_value"],
                "orders_match": signature_match,
                "orders_match_exact": exact_match,
                "max_price_diff": price_diff,
                "max_fee_diff": fee_diff,
                "native_orders": len(n_orders),
                "engine_orders": len(e_orders),
            }
        )
    (out_root / "parity_round5.json").write_text(
        json.dumps(case_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(rows).to_csv(out_root / "round5_checks.csv", index=False)
    pd.DataFrame(order_rows).to_csv(out_root / "round5_orders.csv", index=False)

    session_rows = []
    uncleared_rows = []
    for name, content in case_results.items():
        for record in content["native"]["sessions"]:
            session_rows.append(
                {
                    "case": name,
                    "impl": "native",
                    "session": record["session"],
                    "terminal": record.get("terminal"),
                    "cash": record.get("cash_after"),
                    "positions": json.dumps(record.get("positions_after", {}), sort_keys=True),
                    "equity": record.get("equity_after"),
                    "pending_exits": json.dumps(record.get("pending_exits", {}), sort_keys=True),
                }
            )
        for record in content["engine"]["daily"]:
            session_rows.append(
                {
                    "case": name,
                    "impl": "engine",
                    "session": record["session"],
                    "terminal": record["session"] == content["engine"]["daily"][-1]["session"],
                    "cash": record["cash"],
                    "positions": json.dumps(record.get("positions", {}), sort_keys=True),
                    "equity": record["nav"],
                    "pending_exits": json.dumps(
                        record.get("pending_exits", {}), sort_keys=True
                    ),
                }
            )
        for symbol, info in content["native"]["terminal_uncleared"].items():
            uncleared_rows.append(
                {
                    "case": name,
                    "impl": "native",
                    "symbol": symbol,
                    "shares": info["amount"],
                    "entry_rate": info["entry_rate"],
                    "last_price": info["last_close"],
                    "reason": "terminal_no_quote",
                }
            )
        for symbol, info in content["engine"].get("uncleared", {}).items():
            uncleared_rows.append(
                {
                    "case": name,
                    "impl": "engine",
                    "symbol": symbol,
                    "shares": info["shares"],
                    "entry_rate": info["entry"],
                    "last_price": info["last_price"],
                    "reason": info["reason"],
                }
            )
    pd.DataFrame(session_rows).to_csv(out_root / "round5_sessions.csv", index=False)
    pd.DataFrame(uncleared_rows).to_csv(out_root / "round5_uncleared.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
