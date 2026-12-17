"""E021B-1：下载 S&P 500 PIT 并集标的的 Alpaca SIP+split 日线（只读行情，不下单）。

输入：
    user_data/data/sp500_membership/symbols_union.txt（由 e021b_1_membership.py 生成）
输出（默认，目录不入 Git）：
    user_data/data/sp500_sip_split/<SYMBOL>-1d.feather（date/open/high/low/close/volume）
    user_data/data/sp500_sip_split/manifest.json（逐标的行数/首末 session/SHA256/错误）

凭据只从环境变量读取（可用 --env-file .env 从本机 .env 载入；不打印、不写入清单）：
    FREQTRADE__EXCHANGE__KEY / FREQTRADE__EXCHANGE__SECRET

用法：
    python scripts/e021b_1_download.py --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
KEY_ENV = "FREQTRADE__EXCHANGE__KEY"
SECRET_ENV = "FREQTRADE__EXCHANGE__SECRET"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if name and name not in os.environ:
            os.environ[name] = value.strip().strip('"').strip("'")


_thread_local = threading.local()


def data_client():
    from alpaca.data.historical import StockHistoricalDataClient

    client = getattr(_thread_local, "client", None)
    if client is None:
        client = StockHistoricalDataClient(os.environ[KEY_ENV], os.environ[SECRET_ENV])
        _thread_local.client = client
    return client


def fetch_symbol(symbol: str, start: pd.Timestamp, end: pd.Timestamp, retries: int = 4) -> dict:
    from alpaca.common.exceptions import APIError
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=start.tz_localize("UTC").to_pydatetime(),
        end=end.tz_localize("UTC").to_pydatetime(),
        adjustment=Adjustment.SPLIT,
        feed=DataFeed.SIP,
    )
    last_error = ""
    for attempt in range(retries):
        try:
            bar_set = data_client().get_stock_bars(request)
            bars = bar_set.data.get(symbol, [])
            return {"symbol": symbol, "status": "ok", "bars": bars}
        except APIError as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            text = str(exc).lower()
            if "not found" in text or "no bars" in text or "invalid symbol" in text:
                return {"symbol": symbol, "status": "unavailable", "error": last_error[:300]}
            time.sleep(1.5 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001 - 下载脚本需记录任何失败
            last_error = f"{type(exc).__name__}: {exc}"
            time.sleep(1.5 * (attempt + 1))
    return {"symbol": symbol, "status": "error", "error": last_error[:300]}


def write_frame(symbol: str, bars, out_dir: Path) -> dict:
    if not bars:
        return {"symbol": symbol, "status": "unavailable", "error": "empty bars"}
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime([bar.timestamp for bar in bars], utc=True),
            "open": [float(bar.open) for bar in bars],
            "high": [float(bar.high) for bar in bars],
            "low": [float(bar.low) for bar in bars],
            "close": [float(bar.close) for bar in bars],
            "volume": [float(bar.volume) for bar in bars],
        }
    )
    frame = frame.drop_duplicates(subset=["date"]).sort_values("date").reset_index(drop=True)
    path = out_dir / f"{symbol.replace('/', '_')}-1d.feather"
    frame.to_feather(path)
    return {
        "symbol": symbol,
        "status": "ok",
        "rows": int(len(frame)),
        "first": str(frame["date"].iloc[0].date()),
        "last": str(frame["date"].iloc[-1].date()),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--symbols-file", default=str(REPO_ROOT / "user_data/data/sp500_membership/symbols_union.txt"))
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "user_data/data/sp500_sip_split"))
    parser.add_argument("--start", default="2022-01-03")
    parser.add_argument("--end", default="2026-10-01", help="排他上界")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="仅下载前 N 个标的（调试用）")
    parser.add_argument("--env-file", default=str(REPO_ROOT / ".env"))
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()

    load_env_file(Path(args.env_file))
    if not os.environ.get(KEY_ENV) or not os.environ.get(SECRET_ENV):
        print(f"missing credentials: {KEY_ENV} / {SECRET_ENV}", file=sys.stderr)
        return 2

    symbols = [line.strip() for line in Path(args.symbols_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit:
        symbols = symbols[: args.limit]
    out_dir = Path(args.data_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = pd.Timestamp(args.start).normalize()
    end = pd.Timestamp(args.end).normalize()

    results: list[dict] = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(fetch_symbol, symbol, start, end): symbol for symbol in symbols}
        for done, future in enumerate(as_completed(futures), start=1):
            record = future.result()
            if record["status"] == "ok":
                record = write_frame(record["symbol"], record["bars"], out_dir)
            results.append(record)
            if done % 50 == 0 or done == len(symbols):
                ok = sum(1 for item in results if item["status"] == "ok")
                print(f"[{done}/{len(symbols)}] ok={ok} elapsed={time.monotonic() - started:.0f}s", flush=True)

    results.sort(key=lambda item: item["symbol"])
    manifest = {
        "experiment": "E021B-1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "feed": "sip",
        "adjustment": "split",
        "timeframe": "1d",
        "window": {"start": str(start.date()), "end_exclusive": str(end.date())},
        "symbols_requested": len(symbols),
        "ok": sum(1 for item in results if item["status"] == "ok"),
        "unavailable": sum(1 for item in results if item["status"] == "unavailable"),
        "errors": sum(1 for item in results if item["status"] == "error"),
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "items": results,
    }
    manifest_path = Path(args.manifest) if args.manifest else out_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: manifest[k] for k in ("symbols_requested", "ok", "unavailable", "errors", "elapsed_seconds")}, ensure_ascii=False))
    if manifest["errors"]:
        print(json.dumps([item for item in results if item["status"] == "error"][:10], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
