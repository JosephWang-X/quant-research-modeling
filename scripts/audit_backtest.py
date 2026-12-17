"""审计 Freqtrade 回测结果：读取指定 ZIP 与策略，重算原生往返金额。

对应执行计划书 Task 8：
- 输入必须明确为结果 ZIP 与策略名，不"找最近的任意 JSON"。
- 读取 ZIP 内主结果 JSON 的 strategy[策略名].trades。
- 无交易时报告 0 笔，不退回旧结果。
- 金额差异容差 0.01 美元；不平项以非零状态退出。

用法：
    python scripts/audit_backtest.py \
        --zip user_data/backtest_results/backtest-result-2026-10-29_10-00-00.zip \
        --strategy HoldSample \
        --out reports/trades-audit.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
import zipfile
from pathlib import Path


TOLERANCE = 0.01
NUMERIC_FIELDS = [
    "amount",
    "open_rate",
    "close_rate",
    "stake_amount",
    "fee_open",
    "fee_close",
    "profit_abs",
]


def validate_trade(trade: dict) -> list[str]:
    """校验已平仓交易的必需字段、有限性与合法范围。"""
    issues: list[str] = []
    if not trade.get("pair"):
        issues.append("缺少 pair")
    for field in NUMERIC_FIELDS:
        if field not in trade or trade[field] is None:
            issues.append(f"缺少字段 {field}")
            continue
        try:
            value = float(trade[field])
        except (TypeError, ValueError):
            issues.append(f"{field} 无法转为数值")
            continue
        if not math.isfinite(value):
            issues.append(f"{field} 非有限值")
            continue
        if field in {"amount", "open_rate", "close_rate", "stake_amount"} and value <= 0:
            issues.append(f"{field} 非正")
        if field in {"fee_open", "fee_close"} and value < 0:
            issues.append(f"{field} 为负")
    return issues


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_main_result(zip_path: Path) -> dict:
    """从 ZIP 中找出包含 strategy 字段的主结果 JSON。"""
    with zipfile.ZipFile(zip_path) as archive:
        candidates = [
            name
            for name in archive.namelist()
            if name.endswith(".json") and not name.endswith("_config.json")
        ]
        for name in candidates:
            try:
                payload = json.loads(archive.read(name).decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                continue
            if isinstance(payload, dict) and "strategy" in payload:
                return payload
    raise SystemExit(f"{zip_path} 中没有找到包含 strategy 字段的主结果 JSON")


def recompute_round_trip(trade: dict) -> dict:
    """按原生现货往返重算利润。

    注意：Freqtrade 持久化的 open_rate 是展示精度取整后的价格，实际入场本金
    应取 stake_amount；用 open_rate × amount 重算会引入取整差。
    """
    amount = float(trade.get("amount") or 0.0)
    open_rate = float(trade.get("open_rate") or 0.0)
    close_rate = float(trade.get("close_rate") or 0.0)
    fee_open = float(trade.get("fee_open") or 0.0)
    fee_close = float(trade.get("fee_close") or 0.0)
    stake = float(trade.get("stake_amount") or (open_rate * amount))

    entry_value = stake
    exit_value = close_rate * amount
    fees = entry_value * fee_open + exit_value * fee_close
    return {
        "entry_value": entry_value,
        "exit_value": exit_value,
        "fees": fees,
        "profit_recomputed": exit_value - entry_value - fees,
        "profit_reported": float(trade.get("profit_abs") or 0.0),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", required=True, dest="zip_path")
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--out", default="reports/trades-audit.csv")
    args = parser.parse_args()

    zip_path = Path(args.zip_path)
    if not zip_path.is_file():
        print(f"结果文件不存在: {zip_path}", file=sys.stderr)
        return 2

    payload = load_main_result(zip_path)
    strategies = payload.get("strategy", {})
    if args.strategy not in strategies:
        available = ", ".join(sorted(strategies))
        print(f"策略 {args.strategy} 不在结果中；可用: {available}", file=sys.stderr)
        return 2

    trades = strategies[args.strategy].get("trades") or []
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    mismatches = []
    invalid = []
    open_trades = 0
    for trade in trades:
        if trade.get("is_open"):
            open_trades += 1
            continue
        issues = validate_trade(trade)
        if issues:
            invalid.append(
                {
                    "pair": trade.get("pair"),
                    "open_date": trade.get("open_date"),
                    "issues": issues,
                }
            )
            continue
        calc = recompute_round_trip(trade)
        diff = calc["profit_recomputed"] - calc["profit_reported"]
        row = {
            "pair": trade.get("pair"),
            "enter_tag": trade.get("enter_tag"),
            "exit_reason": trade.get("exit_reason"),
            "open_date": trade.get("open_date"),
            "close_date": trade.get("close_date"),
            "open_rate": trade.get("open_rate"),
            "close_rate": trade.get("close_rate"),
            "amount": trade.get("amount"),
            "fee_open": trade.get("fee_open"),
            "fee_close": trade.get("fee_close"),
            "entry_value": round(calc["entry_value"], 4),
            "exit_value": round(calc["exit_value"], 4),
            "fees": round(calc["fees"], 4),
            "profit_reported": round(calc["profit_reported"], 4),
            "profit_recomputed": round(calc["profit_recomputed"], 4),
            "diff": round(diff, 4),
        }
        rows.append(row)
        if abs(diff) > TOLERANCE:
            mismatches.append(row)

    fieldnames = list(rows[0]) if rows else [
        "pair", "enter_tag", "exit_reason", "open_date", "close_date",
        "open_rate", "close_rate", "amount", "fee_open", "fee_close",
        "entry_value", "exit_value", "fees", "profit_reported",
        "profit_recomputed", "diff",
    ]
    with out_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "zip": str(zip_path),
        "zip_sha256": sha256_file(zip_path),
        "strategy": args.strategy,
        "trades_total": len(trades),
        "closed_trades": len(rows),
        "open_trades_skipped": open_trades,
        "invalid_trades": invalid,
        "mismatches": len(mismatches),
        "tolerance": TOLERANCE,
        "csv": str(out_path),
    }
    summary_path = out_path.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"策略 {args.strategy}: 交易 {len(trades)} 笔，已平仓 {len(rows)} 笔，"
        f"未平仓 {open_trades} 笔，无效记录 {len(invalid)} 笔，金额不平 {len(mismatches)} 笔"
    )
    print(f"CSV: {out_path}")
    print(f"摘要: {summary_path}")

    if invalid:
        for item in invalid[:10]:
            print(f"  无效: {item['pair']} {item['open_date']}: {item['issues']}", file=sys.stderr)
    if mismatches:
        for row in mismatches[:10]:
            print(
                f"  不平: {row['pair']} {row['open_date']} "
                f"reported={row['profit_reported']} recomputed={row['profit_recomputed']} "
                f"diff={row['diff']}",
                file=sys.stderr,
            )
    if invalid or mismatches:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
