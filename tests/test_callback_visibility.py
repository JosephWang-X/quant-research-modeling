"""回调可见范围回归：预热不得让已超限的跳空被放行。

对应成果复核 D2。测试使用合成数据与离线市场定义，不读取凭据。
结果从本次唯一输出 ZIP 读取，不解析终端表格。
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import make_synthetic_data as synth  # noqa: E402
from audit_backtest import load_main_result  # noqa: E402


def run_backtest(strategy: str, data_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("FREQTRADE__")}
    env["PYTHONIOENCODING"] = "utf-8"
    executable = Path(sys.executable).parent / "freqtrade.exe"
    command = [
        str(executable),
        "backtesting",
        "--config",
        str(ROOT / "user_data" / "configs" / "base.json"),
        "--config",
        str(ROOT / "user_data" / "configs" / "hold_sample_single.json"),
        "--strategy",
        strategy,
        "--datadir",
        str(data_dir),
        "--timerange",
        "20240102-20240113",
        "--export",
        "trades",
        "--backtest-directory",
        str(out_dir),
        "--cache",
        "none",
    ]
    result = subprocess.run(
        command,
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )
    assert result.returncode == 0, (result.stdout + result.stderr)[-2000:]


def unique_zip(out_dir: Path) -> Path:
    files = sorted(out_dir.glob("*.zip"), key=lambda p: p.stat().st_mtime)
    assert len(files) == 1, f"期望 1 个结果 ZIP，实际 {len(files)}: {files}"
    return files[0]


def total_trades(zip_path: Path, strategy: str) -> int:
    payload = load_main_result(zip_path)
    return int(payload["strategy"][strategy]["total_trades"])


def test_warm_preheat_gap_rejected(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    synth.build("gap_entry_warm").to_feather(data_dir / "SPY_USD-1d.feather")
    out_dir = tmp_path / "results"
    run_backtest("GapFilterWarmProbe", data_dir, out_dir)
    assert total_trades(unique_zip(out_dir), "GapFilterWarmProbe") == 0


def test_no_filter_control_still_trades(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    synth.build("gap_entry_warm").to_feather(data_dir / "SPY_USD-1d.feather")
    out_dir = tmp_path / "results"
    run_backtest("GapFilterWarmProbeNoFilter", data_dir, out_dir)
    assert total_trades(unique_zip(out_dir), "GapFilterWarmProbeNoFilter") == 1
