"""比较两次回测的交易记录，验证同一快照的可重复性。

用法：
    python scripts/compare_backtest_trades.py --left a.zip --right b.zip \
        --strategy HoldSample
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_backtest import load_main_result  # noqa: E402


FIELDS = [
    "pair",
    "open_date",
    "close_date",
    "open_rate",
    "close_rate",
    "amount",
    "stake_amount",
    "fee_open",
    "fee_close",
    "profit_abs",
    "exit_reason",
    "enter_tag",
]


def normalized(trades: list[dict]) -> list[dict]:
    rows = []
    for trade in trades:
        row = {}
        for key in FIELDS:
            value = trade.get(key)
            if isinstance(value, float):
                value = round(value, 10)
            row[key] = value
        rows.append(row)
    rows.sort(key=lambda r: (str(r["pair"]), str(r["open_date"])))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", required=True)
    parser.add_argument("--right", required=True)
    parser.add_argument("--strategy", required=True)
    args = parser.parse_args()

    left = normalized(load_main_result(Path(args.left))["strategy"][args.strategy]["trades"])
    right = normalized(load_main_result(Path(args.right))["strategy"][args.strategy]["trades"])

    if len(left) != len(right):
        print(f"交易数量不同: {len(left)} vs {len(right)}", file=sys.stderr)
        return 1

    mismatches = 0
    for i, (a, b) in enumerate(zip(left, right)):
        for key in FIELDS:
            va, vb = a[key], b[key]
            if isinstance(va, float) and isinstance(vb, float):
                if not math.isclose(va, vb, rel_tol=0, abs_tol=1e-9):
                    mismatches += 1
                    print(f"第 {i + 1} 笔 {key}: {va} != {vb}", file=sys.stderr)
            elif va != vb:
                mismatches += 1
                print(f"第 {i + 1} 笔 {key}: {va!r} != {vb!r}", file=sys.stderr)

    print(f"策略 {args.strategy}: {len(left)} 笔交易，字段差异 {mismatches} 处")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
