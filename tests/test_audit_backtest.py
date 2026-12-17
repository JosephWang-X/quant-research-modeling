"""audit_backtest.py 的离线 ZIP 合成测试。"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_backtest  # noqa: E402


def make_zip(path: Path, strategy: str, trades: list[dict]) -> Path:
    payload = {"strategy": {strategy: {"trades": trades}}, "strategy_comparison": []}
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("backtest-result.json", json.dumps(payload))
        archive.writestr("backtest-result_config.json", json.dumps({"exchange": {}}))
    return path


def run_audit(zip_path: Path, strategy: str, out: Path) -> int:
    old_argv = sys.argv
    sys.argv = [
        "audit_backtest.py",
        "--zip", str(zip_path),
        "--strategy", strategy,
        "--out", str(out),
    ]
    try:
        return audit_backtest.main()
    finally:
        sys.argv = old_argv


def trade(profit_abs: float) -> dict:
    return {
        "pair": "AAPL/USD",
        "enter_tag": "test",
        "exit_reason": "exit_signal",
        "open_date": "2024-01-03 14:30:00",
        "close_date": "2024-01-10 14:30:00",
        "open_rate": 100.0,
        "close_rate": 110.0,
        "amount": 10.0,
        "stake_amount": 1000.0,
        "fee_open": 0.001,
        "fee_close": 0.001,
        "profit_abs": profit_abs,
        "is_open": False,
    }


def test_balanced_trade_passes(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "r.zip", "S", [trade(97.9)])
    out = tmp_path / "audit.csv"
    assert run_audit(zip_path, "S", out) == 0
    summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["closed_trades"] == 1
    assert summary["mismatches"] == 0
    assert summary["zip_sha256"]


def test_mismatch_fails(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "r.zip", "S", [trade(120.0)])
    assert run_audit(zip_path, "S", tmp_path / "audit.csv") == 1


def test_missing_strategy_exits_2(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "r.zip", "S", [trade(97.9)])
    assert run_audit(zip_path, "Other", tmp_path / "audit.csv") == 2


def test_zero_trades_reports_zero(tmp_path: Path) -> None:
    zip_path = make_zip(tmp_path / "r.zip", "S", [])
    out = tmp_path / "audit.csv"
    assert run_audit(zip_path, "S", out) == 0
    summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["trades_total"] == 0
    assert summary["closed_trades"] == 0


def test_open_trade_skipped(tmp_path: Path) -> None:
    item = trade(97.9)
    item["is_open"] = True
    item["close_rate"] = None
    zip_path = make_zip(tmp_path / "r.zip", "S", [item])
    out = tmp_path / "audit.csv"
    assert run_audit(zip_path, "S", out) == 0
    summary = json.loads(out.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert summary["open_trades_skipped"] == 1
    assert summary["closed_trades"] == 0


def test_missing_file_exits_2(tmp_path: Path) -> None:
    assert run_audit(tmp_path / "nope.zip", "S", tmp_path / "audit.csv") == 2
