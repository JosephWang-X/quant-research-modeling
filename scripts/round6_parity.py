"""E021A 第六轮：隔离证据、复核现金边界，并对账 STR-02 真实 SIP 路径。

用法：
    /c/Windows/miniconda3/python.exe scripts/round6_parity.py --run-id <唯一ID>

所有输出写入 user_data/backtest_results/cc_e021a_round6/<run-id>/；
不读取任意“最新结果”，不删除既有目录，不触碰第五轮归档。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_VENV_SITE = ROOT / ".venv" / "Lib" / "site-packages"
if _VENV_SITE.is_dir() and str(_VENV_SITE) not in sys.path:
    sys.path.insert(0, str(_VENV_SITE))
_VENDOR = ROOT / "vendor" / "freqtrade-stocks"
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from ccxt import ROUND_UP, TICK_SIZE  # noqa: E402
from freqtrade.data.btanalysis.historic_precision import get_tick_size_over_time  # noqa: E402
from freqtrade.exchange.exchange_utils import price_to_precision  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
import round5_parity as r5  # noqa: E402
import strategy_engine as eng  # noqa: E402

RESULTS_BASE = (ROOT / "user_data" / "backtest_results").resolve()
SIP_DATA = ROOT / "user_data" / "data" / "alpacastocks_sip_split"
SIP_SYMBOLS = [
    "AAPL/USD",
    "AMD/USD",
    "AMZN/USD",
    "AVGO/USD",
    "GOOGL/USD",
    "META/USD",
    "MSFT/USD",
    "NFLX/USD",
    "NVDA/USD",
    "TSLA/USD",
]
SIP_START = pd.Timestamp("2024-01-02")
SIP_END = pd.Timestamp("2026-10-01")
SIP_TIMERANGE = "20240102-20261001"
ROUND5 = ROOT / "user_data" / "backtest_results" / "cc_e021a_round5"
ROUND5_ARCHIVE_GROUPS = (
    "data",
    "config",
    "result_zip",
    "session_log",
    "real_data_result",
    "table",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def load_zip_strategy(zip_path: Path, strategy: str) -> dict:
    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if n.endswith(".json") and "config" not in n]
        if len(names) != 1:
            raise RuntimeError(f"{zip_path} 期望 1 个结果 JSON，实际 {names}")
        payload = json.loads(archive.read(names[0]))
    return payload["strategy"][strategy]


def archive_check() -> dict:
    """核对第五轮最终归档（数据/配置/ZIP/日志/表格）哈希未变。"""
    hashes = json.loads((ROUND5 / "hashes.json").read_text(encoding="utf-8"))
    bad = []
    checked = 0
    groups = {}
    for group in ROUND5_ARCHIVE_GROUPS:
        groups[group] = 0
        for relative, expected in hashes[group].items():
            checked += 1
            groups[group] += 1
            actual = sha256(ROOT / relative)
            if actual != expected:
                bad.append({"group": group, "path": relative, "expected": expected, "actual": actual})
    return {"checked": checked, "groups": groups, "bad": bad}


# ---------------------------------------------------------------------------
# SIP 原生运行
# ---------------------------------------------------------------------------


def write_sip_config(root: Path, name: str, strategy: str) -> Path:
    """生成 SIP 原生配置；日志路径必须相对项目根（与 round5 相同约定）。

    Freqtrade 以本机默认编码读取 JSON，含中文的绝对路径会被解码成错误目录，
    导致会话/信号/诊断日志写到别处而后续读取失败。命令行参数不受此影响。
    """
    sip_root = root / "sip"
    rel = lambda p: Path(p).resolve().relative_to(ROOT).as_posix()  # noqa: E731
    config = {
        "research_session_scheduler": True,
        "research_session_log": rel(sip_root / "session_logs" / f"{name}.json"),
        "research_diagnostic_log": rel(sip_root / "diagnostics" / f"{name}.jsonl"),
        "research_signal_log": rel(sip_root / "signals" / f"{name}.jsonl"),
        "research_signal_log_start": "2024-01-02",
        "max_open_trades": 5,
        "exchange": {"pair_whitelist": SIP_SYMBOLS, "data_feed": "sip"},
    }
    path = sip_root / "configs" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    dump_json(path, config)
    return path


def run_sip_native(root: Path, name: str, strategy: str) -> dict:
    sip_root = root / "sip"
    out_dir = sip_root / "results" / name
    if out_dir.exists():
        raise FileExistsError(f"结果目录已存在: {out_dir}")
    out_dir.mkdir(parents=True)
    config = write_sip_config(root, name, strategy)
    env = {key: value for key, value in os.environ.items() if not key.startswith("FREQTRADE__")}
    env["PYTHONIOENCODING"] = "utf-8"
    command = [
        str(ROOT / ".venv" / "Scripts" / "freqtrade.exe"),
        "backtesting",
        "--config",
        str(ROOT / "user_data" / "configs" / "base.json"),
        "--config",
        str(config),
        "--strategy",
        strategy,
        "--datadir",
        str(SIP_DATA),
        "--timerange",
        SIP_TIMERANGE,
        "--export",
        "trades",
        "--backtest-directory",
        str(out_dir),
        "--cache",
        "none",
    ]
    process = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    (out_dir / f"{name}.log").write_text(
        process.stdout + "\n---STDERR---\n" + process.stderr, encoding="utf-8"
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"{name} SIP 回测失败，退出码 {process.returncode}\n"
            + (process.stdout + process.stderr)[-3000:]
        )
    zips = sorted(out_dir.glob("*.zip"))
    if len(zips) != 1:
        raise RuntimeError(f"{name} 期望 1 个 ZIP，实际 {zips}")
    stats = load_zip_strategy(zips[0], strategy)
    session_log = sip_root / "session_logs" / f"{name}.json"
    signal_log = sip_root / "signals" / f"{name}.jsonl"
    diagnostic_log = sip_root / "diagnostics" / f"{name}.jsonl"
    sessions = json.loads(session_log.read_text(encoding="utf-8"))
    return {
        "strategy": strategy,
        "zip": str(zips[0]),
        "zip_sha256": sha256(zips[0]),
        "session_log": str(session_log),
        "session_log_sha256": sha256(session_log),
        "signal_log": str(signal_log),
        "signal_log_sha256": sha256(signal_log),
        "diagnostic_log": str(diagnostic_log),
        "diagnostic_log_sha256": sha256(diagnostic_log),
        "final_balance": stats.get("final_balance"),
        "total_trades": stats.get("total_trades"),
        "trades": stats.get("trades", []),
        "sessions": sessions.get("sessions", []),
        "terminal_uncleared": sessions.get("terminal_uncleared", {}),
    }


def run_engine_sip(name: str, rule_set: str) -> dict:
    frames = eng.load_frames(SIP_DATA, SIP_SYMBOLS, SIP_START, SIP_END)
    config = eng.StrategyConfig(
        name=name,
        use_filters=True,
        rule_set=rule_set,
        rules=eng.PortfolioRules(stop_max=0.05 if rule_set == "str02" else 0.08),
    )
    return eng.run(frames, config, SIP_START, SIP_END, initial_cash=100000, terminal_liquidate=True)


# ---------------------------------------------------------------------------
# 事件提取与有序比较
# ---------------------------------------------------------------------------


def _trade_order(trade: dict, side: str) -> dict | None:
    for order in trade.get("orders", []):
        if bool(order.get("ft_is_entry")) == (side == "buy"):
            return order
    return None


def native_events(native: dict) -> list[dict]:
    """从调度器会话日志提取有序事件，并从 ZIP 交易读取实际订单价格/费用。"""
    entries = defaultdict(list)
    exits = defaultdict(list)
    entry_snapshots = {
        (entry["pair"], record["session"], float(entry["amount"])): entry
        for record in native["sessions"] for entry in record["entries"]
    }
    for trade in native["trades"]:
        entries[(trade["pair"], trade["open_date"][:10], float(trade["amount"]))].append(trade)
        exits[
            (
                trade["pair"],
                trade["close_date"][:10],
                float(trade["amount"]),
                trade.get("exit_reason"),
            )
        ].append(trade)

    def attach(pair: str, session: str, amount: float, reason: str | None, phase: str) -> dict:
        trade = None
        if phase == "entry":
            bucket = entries.get((pair, session, float(amount)), [])
            trade = bucket.pop(0) if bucket else None
            side = "buy"
        else:
            bucket = exits.get((pair, session, float(amount), reason), [])
            trade = bucket.pop(0) if bucket else None
            side = "sell"
        order = _trade_order(trade, side) if trade else None
        # 终端未清算持仓不在已平仓 ZIP 中；使用调度日志直接保存的真实 Trade 字段。
        snapshot = entry_snapshots.get((pair, session, float(amount))) if (
            phase == "entry" and trade is None and pair in native.get("terminal_uncleared", {})
        ) else None
        price = (float(order["safe_price"]) if order else
                 float(snapshot["stake"]) / float(amount) if snapshot else float("nan"))
        fee = (
            float(order["cost"]) - float(order["amount"]) * float(order["safe_price"])
            if order
            else float(snapshot["stake"]) * float(snapshot["fee_open"]) if snapshot else float("nan")
        )
        return {
            "session": session,
            "phase": phase,
            "symbol": pair,
            "shares": float(amount),
            "price": price,
            "fee": round(fee, 6),
            "reason": reason,
            "order_found": order is not None,
            "trade_snapshot_found": snapshot is not None,
            "fee_source": "zip_order" if order else "session_trade" if snapshot else "missing",
            "entry_session": trade["open_date"][:10] if trade else session if snapshot else None,
            "stop_abs": float(trade["stop_loss_abs"]) if trade and trade.get("stop_loss_abs") is not None else None,
            "open_rate": float(trade["open_rate"]) if trade else None,
            "close_rate": float(trade["close_rate"]) if trade else None,
        }

    events = []
    for record in native["sessions"]:
        for exit_ in record["opening_exits"]:
            events.append(
                attach(exit_["pair"], record["session"], exit_["amount"], exit_["reason"], "open_exit")
            )
        for entry in record["entries"]:
            events.append(attach(entry["pair"], record["session"], entry["amount"], "entry", "entry"))
        for stop in record["intraday_stops"]:
            events.append(
                attach(stop["pair"], record["session"], stop["amount"], stop["reason"], "intraday")
            )
    return events


def engine_events(engine: dict) -> list[dict]:
    events = []
    for order in engine["orders"]:
        if order["side"] == "buy":
            phase = "entry"
        elif order["reason"] == "stop_intraday":
            phase = "intraday"
        else:
            phase = "open_exit"
        events.append(
            {
                "session": order["session"],
                "phase": phase,
                "symbol": order["symbol"],
                "shares": float(order["shares"]),
                "price": float(order["price"]),
                "fee": round(float(order["fee"]), 6),
                "reason": "entry" if order["side"] == "buy" else order["reason"],
            }
        )
    return events


def ordered_event_check(native: list[dict], engine: list[dict]) -> dict:
    """按 session 与阶段比较；入场顺序严格比较，退出同阶段按代码规范化。"""
    native_by_session = defaultdict(list)
    engine_by_session = defaultdict(list)
    for event in native:
        native_by_session[event["session"]].append(event)
    for event in engine:
        engine_by_session[event["session"]].append(event)
    mismatches = []
    sessions = sorted(set(native_by_session) | set(engine_by_session))
    for session in sessions:
        left = native_by_session.get(session, [])
        right = engine_by_session.get(session, [])
        for phase in ("open_exit", "entry", "intraday"):
            lphase = [e for e in left if e["phase"] == phase]
            rphase = [e for e in right if e["phase"] == phase]
            if phase == "entry":
                lkey = [(e["symbol"], e["shares"], e["reason"]) for e in lphase]
                rkey = [(e["symbol"], e["shares"], e["reason"]) for e in rphase]
            else:
                lkey = sorted((e["symbol"], e["shares"], e["reason"]) for e in lphase)
                rkey = sorted((e["symbol"], e["shares"], e["reason"]) for e in rphase)
            if lkey != rkey:
                mismatches.append({"session": session, "phase": phase, "native": lkey, "engine": rkey})
    raw_key = lambda event: (
        event["session"], event["phase"], event["symbol"], event["shares"], event["reason"]
    )
    native_raw = [raw_key(event) for event in native]
    engine_raw = [raw_key(event) for event in engine]
    raw_differences = [
        {
            "index": index,
            "native": native_raw[index] if index < len(native_raw) else None,
            "engine": engine_raw[index] if index < len(engine_raw) else None,
        }
        for index in range(max(len(native_raw), len(engine_raw)))
        if (native_raw[index] if index < len(native_raw) else None)
        != (engine_raw[index] if index < len(engine_raw) else None)
    ]
    return {
        "match": not mismatches,
        "raw_order_match": not raw_differences,
        "raw_order_differences": raw_differences,
        "native_events": len(native),
        "engine_events": len(engine),
        "mismatches": mismatches,
    }


# ---------------------------------------------------------------------------
# 价格 tick 与现金归因
# ---------------------------------------------------------------------------


def tick_series(data_dir: Path, symbols: list[str]) -> dict[str, pd.Series]:
    result = {}
    for symbol in symbols:
        frame = pd.read_feather(data_dir / f"{symbol.replace('/', '_')}-1d.feather")
        result[symbol] = get_tick_size_over_time(frame.copy())
    return result


def tick_at(series: pd.Series, session: str) -> float:
    stamp = pd.Timestamp(session).tz_localize("UTC")
    value = series.asof(stamp)
    # 全整数报价可能没有可推断的小数位；与离线 alpacastocks 市场回退值一致。
    return float(value) if pd.notna(value) else 0.01


def round_tick(price: float, tick: float) -> float:
    if not tick or np.isnan(tick):
        return price
    return float(price_to_precision(price, tick, TICK_SIZE))


def reconcile_events(native: list[dict], engine: list[dict], ticks: dict[str, pd.Series]) -> tuple[list[dict], dict]:
    rows = []
    residual_max = 0.0
    # 金额按事件身份配对；原始排列差异由 ordered_event_check 单独保留，不能吞掉尾部事件。
    available = defaultdict(list)
    for index, event in enumerate(engine):
        available[(event["session"], event["phase"], event["symbol"])].append((index, event))
    for native_index, left in enumerate(native):
        bucket = available[(left["session"], left["phase"], left["symbol"])]
        if not bucket:
            rows.append({"error": "辅助引擎缺少对应事件", "native": left})
            continue
        engine_index, right = bucket.pop(0)
        buy = left["phase"] == "entry"
        native_delta = (
            -(left["price"] * left["shares"] + left["fee"])
            if buy
            else left["price"] * left["shares"] - left["fee"]
        )
        engine_delta = (
            -(right["price"] * right["shares"] + right["fee"])
            if buy
            else right["price"] * right["shares"] - right["fee"]
        )
        share_diff = left["shares"] - right["shares"]
        price_diff = left["price"] - right["price"]
        fee_diff = left["fee"] - right["fee"]
        if buy:
            share_effect = -share_diff * right["price"]
            price_effect = -left["shares"] * price_diff
        else:
            share_effect = share_diff * right["price"]
            price_effect = left["shares"] * price_diff
        fee_effect = -fee_diff
        residual = (native_delta - engine_delta) - (share_effect + price_effect + fee_effect)
        residual_max = max(residual_max, abs(residual))
        # 框架在建仓时保存 tick；退出日行情精度变化不会修改这笔交易的价格精度。
        entry_session = left["entry_session"]
        tick = tick_at(ticks[left["symbol"]], entry_session)
        if buy:
            expected_price = right["price"]
        elif left["phase"] == "intraday":
            # 已登记成本为单边5bps：先对多头保护位向上取整，再加卖出滑点、取整成交价。
            stop = right["price"] / (1 - 5 / 10000)
            normalized_stop = price_to_precision(stop, tick, TICK_SIZE, rounding_mode=ROUND_UP)
            expected_price = round_tick(normalized_stop * (1 - 5 / 10000), tick)
        else:
            expected_price = round_tick(right["price"], tick)
        tick_residual = left["price"] - expected_price
        rows.append(
            {
                "session": left["session"],
                "entry_session": entry_session,
                "native_event_index": native_index,
                "engine_event_index": engine_index,
                "phase": left["phase"],
                "symbol": left["symbol"],
                "shares_native": left["shares"],
                "shares_engine": right["shares"],
                "price_native": left["price"],
                "price_engine": right["price"],
                "price_diff": price_diff,
                "tick": tick,
                "tick_expected": expected_price,
                "tick_residual": tick_residual,
                "fee_native": left["fee"],
                "fee_engine": right["fee"],
                "fee_diff": fee_diff,
                "cash_delta_native": native_delta,
                "cash_delta_engine": engine_delta,
                "delta_diff": native_delta - engine_delta,
                "share_effect": share_effect,
                "price_effect": price_effect,
                "fee_effect": fee_effect,
                "recon_residual": residual,
                "reason": left["reason"],
            }
        )
    for bucket in available.values():
        for _, event in bucket:
            rows.append({"error": "原生端缺少对应事件", "engine": event})
    errors = [row for row in rows if "error" in row]
    summary = {
        "orders": len(rows),
        "errors": errors,
        "price_model_match": not errors and all(
            np.isfinite(row["tick_residual"]) and abs(row["tick_residual"]) <= 1e-9
            for row in rows
        ),
        "max_recon_residual": residual_max,
        "max_tick_residual": max((abs(row.get("tick_residual", 0.0)) for row in rows), default=0.0),
        "tick_residual_over_tick": [
            row
            for row in rows
            if "tick" in row
            and not np.isnan(row["tick"])
            and abs(row.get("tick_residual", 0.0)) > row["tick"] / 2 + 1e-9
        ],
    }
    return rows, summary


def daily_cash_check(native: dict, engine: dict, reconciliation: list[dict]) -> tuple[list[dict], dict]:
    engine_daily = {row["session"]: row for row in engine["daily"]}
    delta_by_session = defaultdict(float)
    for row in reconciliation:
        if "session" in row:
            delta_by_session[row["session"]] += row["delta_diff"]
    rows = []
    cumulative = 0.0
    max_residual = 0.0
    max_cash_diff = 0.0
    max_equity_diff = 0.0
    for record in native["sessions"]:
        session = record["session"]
        cumulative += delta_by_session.get(session, 0.0)
        engine_row = engine_daily.get(session)
        if engine_row is None:
            continue
        cash_diff = record["cash_after"] - engine_row["cash"]
        equity_diff = record["equity_after"] - engine_row["nav"]
        residual = cash_diff - cumulative
        max_residual = max(max_residual, abs(residual))
        max_cash_diff = max(max_cash_diff, abs(cash_diff))
        max_equity_diff = max(max_equity_diff, abs(equity_diff))
        rows.append(
            {
                "session": session,
                "native_cash": record["cash_after"],
                "engine_cash": engine_row["cash"],
                "cash_diff": cash_diff,
                "attributed_cash_diff": cumulative,
                "cash_residual": residual,
                "native_equity": record["equity_after"],
                "engine_equity": engine_row["nav"],
                "equity_diff": equity_diff,
                "equity_residual": equity_diff - cash_diff,
            }
        )
    summary = {
        "sessions": len(rows),
        "max_cash_diff": max_cash_diff,
        "max_equity_diff": max_equity_diff,
        "max_cash_residual": max_residual,
        "max_equity_residual": max(abs(row["equity_residual"]) for row in rows) if rows else 0.0,
    }
    return rows, summary


# ---------------------------------------------------------------------------
# 特征与拒单对账
# ---------------------------------------------------------------------------


def read_signal_log(path: Path) -> dict[tuple[str, str], dict]:
    rows = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            rows[(record["pair"], record["date"])] = record
    return rows


def engine_feature_rows(rule_set: str) -> dict[tuple[str, str], dict]:
    frames = eng.load_frames(SIP_DATA, SIP_SYMBOLS, SIP_START, SIP_END)
    config = eng.StrategyConfig(
        name=rule_set,
        use_filters=True,
        rule_set=rule_set,
        rules=eng.PortfolioRules(stop_max=0.05 if rule_set == "str02" else 0.08),
    )
    features = {symbol: eng.compute_features(frame, config) for symbol, frame in frames.items()}
    eng.prepare_signals(features, config)
    rows = {}
    for symbol, frame in features.items():
        ret63 = frame["close"] / frame["close"].shift(63) - 1
        for session, row in frame.loc[SIP_START : SIP_END - pd.Timedelta(days=1)].iterrows():
            rows[(symbol, str(session.date()))] = {
                "eligible": bool(row["eligible"]),
                "entry": bool(row["entry_signal"]),
                "exit": bool(row["exit_signal"]),
                "stop_price": None if pd.isna(row["stop_price"]) else float(row["stop_price"]),
                "rs_rank": None if pd.isna(row["rs_rank"]) else float(row["rs_rank"]),
                "ret126": None if pd.isna(row["ret126"]) else float(row["ret126"]),
                "ret63": None if pd.isna(ret63.loc[session]) else float(ret63.loc[session]),
            }
    return rows


def compare_features(native_rows: dict, engine_rows: dict) -> tuple[list[dict], dict]:
    mismatches = []
    counts = Counter()
    for key in sorted(set(native_rows) & set(engine_rows)):
        native = native_rows[key]
        engine = engine_rows[key]
        checks = {
            "eligible": bool(native["eligible"]) == bool(engine["eligible"]),
            "entry": bool(native["entry"]) == bool(engine["entry"]),
            "exit": bool(native["exit"]) == bool(engine["exit"]),
            "stop_price": _float_equal(native["stop_price"], engine["stop_price"], 1e-9),
            "rs_rank": _float_equal(native["rs_rank"], engine["rs_rank"], 1e-12),
            "ret126": _float_equal(native["ret126"], engine["ret126"], 1e-12),
        }
        if "ret63" in native:
            checks["ret63"] = _float_equal(native["ret63"], engine["ret63"], 1e-12)
        for field, passed in checks.items():
            if not passed:
                counts[field] += 1
                if len(mismatches) < 100:
                    mismatches.append(
                        {"pair": key[0], "date": key[1], "field": field, "native": native, "engine": engine}
                    )
    missing_native = sorted(set(engine_rows) - set(native_rows))
    missing_engine = sorted(set(native_rows) - set(engine_rows))
    summary = {
        "dates_compared": len(set(native_rows) & set(engine_rows)),
        "missing_native_dates": len(missing_native),
        "missing_engine_dates": len(missing_engine),
        "native_dates": len(native_rows),
        "engine_dates": len(engine_rows),
        "mismatch_counts": dict(counts),
        "mismatch_rows": len(mismatches),
    }
    return mismatches, summary


def _float_equal(left, right, tolerance: float) -> bool:
    if left is None or right is None:
        return left is None and right is None
    return abs(float(left) - float(right)) <= tolerance


def read_diagnostics(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def rejection_summary(native_diagnostics: list[dict], engine: dict) -> dict:
    native_counts = Counter()
    for record in native_diagnostics:
        if record["event"] == "entry_rejected":
            native_counts[record.get("reason")] += 1
        elif record["event"] == "stake_rejected":
            native_counts[f"stake:{record.get('reason')}"] += 1
    engine_counts = Counter(record["reason"] for record in engine["funnel"]["rejections"])
    return {
        "native": dict(native_counts),
        "engine": dict(engine_counts),
        "native_rejected_rows": [
            record
            for record in native_diagnostics
            if record["event"] in ("entry_rejected", "stake_rejected")
        ],
        "engine_rejected_rows": engine["funnel"]["rejections"],
        "engine_funnel": {
            key: value
            for key, value in engine["funnel"].items()
            if key not in ("rejections", "candidate_details")
        },
    }


# ---------------------------------------------------------------------------
# 合成样例重跑
# ---------------------------------------------------------------------------


def run_synthetic(root: Path) -> tuple[list[dict], dict]:
    cases = r5.build_cases()
    old_path = r5.run_old_path_p06()
    checks = []
    event_rows = []
    results = {}
    failures = []
    for case in cases:
        print(f"[synthetic] {case['name']}", flush=True)
        try:
            row, native_event_rows, engine_event_rows = _run_one_synthetic(case)
        except Exception as exc:  # 单个合成样例失败不阻塞其余样例与真实 SIP 对账
            failures.append(
                {
                    "case": case["name"],
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc().splitlines()[-4:],
                }
            )
            print(f"[synthetic-failed] {case['name']}: {type(exc).__name__}: {exc}", flush=True)
            continue
        checks.append(row)
        results[case["name"]] = {
            "strategy": row["strategy"],
            "native_trades": row["native_trades"],
            "engine_trades": row["engine_trades"],
            "event_check": row["_event_check"],
            "recon_summary": row["_recon_summary"],
            "daily_summary": row["_daily_summary"],
        }
        for event in native_event_rows:
            event_rows.append({"case": case["name"], "impl": "native", **event})
        for event in engine_event_rows:
            event_rows.append({"case": case["name"], "impl": "engine", **event})
    # P05 入场顺序必须严格保持 H,G,E,F,D。
    p05_entries = {}
    frame = pd.DataFrame(event_rows)
    if not frame.empty:
        for name in ("p05_ab", "p05_ha"):
            buys = frame[
                (frame["case"] == name) & (frame["impl"] == "native") & (frame["phase"] == "entry")
            ]
            # 2024-01-09 为信号日，验收的是下一 session 开盘的实际分配顺序。
            buys = buys[buys["session"] == "2024-01-10"]
            p05_entries[name] = buys["symbol"].tolist()
    completed = {row["case"] for row in checks}
    p05_ok = {"p05_ab", "p05_ha"} <= completed and all(
        order == ["H/USD", "G/USD", "E/USD", "F/USD", "D/USD"] for order in p05_entries.values()
    )
    summary = {
        "cases": len(cases),
        "completed": len(checks),
        "failed_cases": failures,
        "all_events_match": all(row["events_match"] for row in checks),
        "all_reconcile": len(checks) == len(cases) and all(
            row["max_recon_residual"] < 1e-6
            and not row["_recon_summary"]["errors"]
            and row["_recon_summary"]["price_model_match"]
            for row in checks
        ),
        "all_daily_residual": all(row["max_cash_residual"] < 1e-6 and row["max_equity_residual"] < 1e-6 for row in checks),
        "p05_entry_orders": p05_entries,
        "p05_entry_order_ok": p05_ok,
        "old_path_p06_buy": [
            {"pair": trade["pair"], "open_date": trade["open_date"], "amount": trade["amount"]}
            for trade in old_path["trades"]
            if trade["pair"] == "B/USD"
        ],
        "cash_boundary": next((row for row in checks if row["case"] == "p02_cash_boundary"), None),
    }
    table_rows = [{key: value for key, value in row.items() if not key.startswith("_")} for row in checks]
    pd.DataFrame(event_rows).to_csv(root / "round6_synthetic_events.csv", index=False)
    pd.DataFrame(table_rows).to_csv(root / "round6_synthetic_checks.csv", index=False)
    return table_rows, summary


def _run_one_synthetic(case: dict) -> tuple[dict, list[dict], list[dict]]:
    """跑单个合成样例并返回对账行；异常由调用方登记，不吞掉细节。"""
    data_dir = r5.write_case_data(case)
    config = r5.write_config(case, data_dir)
    native = r5.run_native(case, data_dir, config)
    engine = r5.run_engine(case, data_dir)
    native_event_rows = native_events(native)
    engine_event_rows = engine_events(engine)
    event_check = ordered_event_check(native_event_rows, engine_event_rows)
    ticks = tick_series(data_dir, case["symbols"])
    reconciliation, recon_summary = reconcile_events(native_event_rows, engine_event_rows, ticks)
    daily_rows, daily_summary = daily_cash_check(native, engine, reconciliation)
    row = {
        "case": case["name"],
        "strategy": case["strategy"],
        "native_trades": native["total_trades"],
        "engine_trades": engine["metrics"]["trades"],
        "events_match": event_check["match"],
        "native_events": event_check["native_events"],
        "engine_events": event_check["engine_events"],
        "max_tick_residual": recon_summary["max_tick_residual"],
        "max_recon_residual": recon_summary["max_recon_residual"],
        "max_cash_diff": daily_summary["max_cash_diff"],
        "max_equity_diff": daily_summary["max_equity_diff"],
        "max_cash_residual": daily_summary["max_cash_residual"],
        "max_equity_residual": daily_summary["max_equity_residual"],
        "_event_check": event_check,
        "_recon_summary": recon_summary,
        "_daily_summary": daily_summary,
    }
    return row, native_event_rows, engine_event_rows


# ---------------------------------------------------------------------------
# SIP 正例与输出
# ---------------------------------------------------------------------------


def positive_examples(native: dict, native_event_rows: list[dict], engine: dict) -> list[dict]:
    engine_rows = engine_events(engine)
    examples = []
    for kind, phase in (("trend_exit", "open_exit"), ("stop_intraday", "intraday")):
        found = False
        for event in native_event_rows:
            if event["phase"] != phase or event["reason"] != kind:
                continue
            trade = next(
                (
                    item
                    for item in native["trades"]
                    if item["pair"] == event["symbol"]
                    and item["close_date"][:10] == event["session"]
                    and float(item["amount"]) == event["shares"]
                    and item.get("exit_reason") == event["reason"]
                ),
                None,
            )
            if trade is None:
                continue
            engine_event = next(
                (
                    row
                    for row in engine_rows
                    if row["session"] == event["session"]
                    and row["symbol"] == event["symbol"]
                    and row["phase"] == event["phase"]
                ),
                None,
            )
            raw = pd.read_feather(SIP_DATA / f"{event['symbol'].replace('/', '_')}-1d.feather")
            raw["session"] = pd.to_datetime(raw["date"], utc=True).dt.date
            entry_day = pd.Timestamp(trade["open_date"][:10]).date()
            exit_day = pd.Timestamp(trade["close_date"][:10]).date()
            history = raw[
                (raw["session"] >= entry_day - pd.Timedelta(days=14))
                & (raw["session"] <= exit_day)
            ]
            examples.append(
                {
                    "kind": kind,
                    "symbol": event["symbol"],
                    "entry_date": str(entry_day),
                    "exit_date": str(exit_day),
                    "entry_rate": trade["open_rate"],
                    "exit_rate": trade["close_rate"],
                    "stop_abs": trade.get("stop_loss_abs"),
                    "amount": trade["amount"],
                    "exit_reason": trade["exit_reason"],
                    "entry_order": _trade_order(trade, "buy"),
                    "exit_order": _trade_order(trade, "sell"),
                    "engine_event": engine_event,
                    "preceding_bars": history.to_dict("records"),
                }
            )
            found = True
            break
        if not found:
            examples.append({"kind": kind, "missing": True})
    return examples


def collect_hashes(root: Path, sip: dict, tables: list[Path]) -> dict:
    code = [
        "scripts/round6_parity.py",
        "scripts/round5_parity.py",
        "scripts/strategy_engine.py",
        "user_data/strategies/Str01Breakout.py",
        "user_data/strategies/Str02Pullback.py",
        "user_data/strategies/ParityProbes.py",
        "tests/test_research_scheduler.py",
        "tests/test_str01_native.py",
        "user_data/configs/base.json",
        "user_data/configs/sip_snapshot.json",
    ]
    vendor = [
        "vendor/freqtrade-stocks/freqtrade/optimize/backtesting.py",
        "vendor/freqtrade-stocks/freqtrade/exchange/alpacastocks.py",
    ]
    patches = ["patches/0006-research-execution.patch", "patches/0007-research-execution.patch"]
    data = {}
    for path in sorted(SIP_DATA.glob("*.feather")):
        data[path.relative_to(ROOT).as_posix()] = sha256(path)
    aggregate = hashlib.sha256(
        "\n".join(f"{key}:{value}" for key, value in sorted(data.items())).encode()
    ).hexdigest()
    results = {}
    for strategy in ("str01", "str02"):
        item = sip.get(strategy)
        if item is None:  # 该策略真实 SIP 运行失败时无结果可哈希
            continue
        results[item["native"]["zip"]] = item["native"]["zip_sha256"]
        results[item["native"]["session_log"]] = item["native"]["session_log_sha256"]
        results[item["native"]["signal_log"]] = item["native"]["signal_log_sha256"]
        results[item["native"]["diagnostic_log"]] = item["native"]["diagnostic_log_sha256"]
    tables_map = {path.relative_to(ROOT).as_posix(): sha256(path) for path in tables}
    return {
        "code": {path: sha256(ROOT / path) for path in code},
        "vendor": {path: sha256(ROOT / path) for path in vendor},
        "patch": {path: sha256(ROOT / path) for path in patches},
        "sip_data": data,
        "sip_data_aggregate": aggregate,
        "results": results,
        "tables": tables_map,
        "run_root": str(root),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    args = parser.parse_args()
    root = r5.set_run_root(RESULTS_BASE / "cc_e021a_round6" / args.run_id)
    root.mkdir(parents=True, exist_ok=True)
    print(f"[run-root] {root}", flush=True)

    archive_before = archive_check()
    if archive_before["bad"]:
        raise RuntimeError(f"第五轮归档在开跑前已不一致: {archive_before['bad'][:3]}")

    synthetic_checks, synthetic_summary = run_synthetic(root)

    sip = {}
    sip_failures = {}
    for key, name, strategy, rule_set, engine_name in (
        ("str01", "str01_sip", "Str01Breakout", "str01", "STR-01"),
        ("str02", "str02_sip", "Str02Pullback", "str02", "STR-02"),
    ):
        print(f"[sip] {name}", flush=True)
        try:
            native = run_sip_native(root, name, strategy)
            engine = run_engine_sip(engine_name, rule_set)
        except Exception as exc:  # 真实 SIP 前置失败必须单独登记，不能吞掉已有部分产物
            sip_failures[key] = {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc().splitlines()[-6:],
            }
            print(f"[sip-failed] {name}: {type(exc).__name__}: {exc}", flush=True)
            continue
        native_event_rows = native_events(native)
        engine_event_rows = engine_events(engine)
        event_check = ordered_event_check(native_event_rows, engine_event_rows)
        ticks = tick_series(SIP_DATA, SIP_SYMBOLS)
        reconciliation, recon_summary = reconcile_events(native_event_rows, engine_event_rows, ticks)
        daily_rows, daily_summary = daily_cash_check(native, engine, reconciliation)
        native_signals = read_signal_log(Path(native["signal_log"]))
        engine_signals = engine_feature_rows(rule_set)
        signal_mismatches, signal_summary = compare_features(native_signals, engine_signals)
        diagnostics = read_diagnostics(Path(native["diagnostic_log"]))
        rejections = rejection_summary(diagnostics, engine)
        sip[key] = {
            "native": {
                key: value
                for key, value in native.items()
                if key not in ("trades", "sessions")
            },
            "engine_metrics": engine["metrics"],
            "engine_funnel": {
                key: value
                for key, value in engine["funnel"].items()
                if key not in ("rejections", "candidate_details")
            },
            "event_check": event_check,
            "recon_summary": recon_summary,
            "daily_summary": daily_summary,
            "signal_summary": signal_summary,
            "rejections": rejections,
            "positive_examples": positive_examples(native, native_event_rows, engine)
            if rule_set == "str02"
            else [],
            "native_terminal_uncleared": native["terminal_uncleared"],
        }
        pd.DataFrame(reconciliation).to_csv(root / f"round6_{key}_reconciliation.csv", index=False)
        pd.DataFrame(daily_rows).to_csv(root / f"round6_{key}_daily.csv", index=False)
        pd.DataFrame(native_event_rows).to_csv(root / f"round6_{key}_native_events.csv", index=False)
        pd.DataFrame(engine_event_rows).to_csv(root / f"round6_{key}_engine_events.csv", index=False)
        pd.DataFrame(signal_mismatches).to_csv(root / f"round6_{key}_signal_mismatches.csv", index=False)
        dump_json(root / f"round6_{key}_rejections.json", rejections)
        if key == "str02":
            dump_json(root / "round6_str02_positive_examples.json", sip[key]["positive_examples"])

    archive_after = archive_check()
    if archive_after["bad"]:
        raise RuntimeError(f"本轮运行后第五轮归档发生变化: {archive_after['bad'][:3]}")

    summary = {
        "run_root": str(root),
        "round5_archive_before": archive_before,
        "round5_archive_after": archive_after,
        "synthetic": synthetic_summary,
        "sip": sip,
        "sip_failures": sip_failures,
        "all_phases_completed": not synthetic_summary["failed_cases"] and not sip_failures,
    }
    tables = [
        path
        for path in (
            root / "round6_synthetic_events.csv",
            root / "round6_synthetic_checks.csv",
            root / "round6_str01_reconciliation.csv",
            root / "round6_str01_daily.csv",
            root / "round6_str02_reconciliation.csv",
            root / "round6_str02_daily.csv",
            root / "round6_str01_signal_mismatches.csv",
            root / "round6_str02_signal_mismatches.csv",
            root / "round6_str02_positive_examples.json",
        )
        if path.exists()
    ]
    dump_json(root / "round6_summary.json", summary)
    hashes = collect_hashes(root, sip, tables)
    dump_json(root / "hashes.json", hashes)
    (root / "hashes.txt").write_text(
        "\n".join(
            f"{digest}  {path}"
            for group, content in hashes.items()
            if isinstance(content, dict)
            for path, digest in content.items()
        )
        + "\n",
        encoding="utf-8",
    )

    def _sip_get(key, *path):
        node = sip.get(key)
        for step in path:
            if node is None:
                return None
            node = node.get(step) if isinstance(node, dict) else None
        return node

    print(json.dumps(
        {
            "run_root": str(root),
            "all_phases_completed": summary["all_phases_completed"],
            "synthetic_completed_cases": synthetic_summary["completed"],
            "synthetic_failed_cases": [row["case"] for row in synthetic_summary["failed_cases"]],
            "synthetic_all_events_match": synthetic_summary["all_events_match"],
            "synthetic_all_reconcile": synthetic_summary["all_reconcile"],
            "p05_entry_order_ok": synthetic_summary["p05_entry_order_ok"],
            "sip_failures": sip_failures,
            "str01_signal_mismatches": _sip_get("str01", "signal_summary", "mismatch_counts"),
            "str02_signal_mismatches": _sip_get("str02", "signal_summary", "mismatch_counts"),
            "str01_events_match": _sip_get("str01", "event_check", "match"),
            "str02_events_match": _sip_get("str02", "event_check", "match"),
            "str01_max_cash_residual": _sip_get("str01", "daily_summary", "max_cash_residual"),
            "str02_max_cash_residual": _sip_get("str02", "daily_summary", "max_cash_residual"),
            "str02_positive_examples": [
                item["kind"] for item in _sip_get("str02", "positive_examples") or []
            ],
            "round5_archive_bad": archive_after["bad"],
        },
        ensure_ascii=False,
        indent=2,
    ))
    if not summary["all_phases_completed"]:
        # 存在登记失败时如实以 3 退出，避免把部分完成当作批次成功。
        sys.exit(3)


if __name__ == "__main__":
    main()
