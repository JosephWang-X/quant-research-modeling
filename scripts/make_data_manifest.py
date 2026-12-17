"""生成行情数据清单：来源、区间、哈希、行数与口径。

用法：
    python scripts/make_data_manifest.py \
        --data-dir user_data/data/alpacastocks_iex_split \
        --symbols AAPL/USD,... --start 2024-01-02 --end 2026-10-01 \
        --feed iex --adjustment split \
        --out-json reports/10-data-manifest-n2.json \
        --out-md reports/10-data-manifest-n2.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(path: Path, symbol: str, feed: str, adjustment: str) -> dict:
    df = pd.read_feather(path)
    ts = pd.to_datetime(df["date"], utc=True)
    sessions = ts.dt.tz_convert("America/New_York").dt.date
    return {
        "symbol": symbol,
        "file": path.name,
        "rows": len(df),
        "first_session": str(sessions.min()),
        "last_session": str(sessions.max()),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
        "modified_at": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
        "feed": feed,
        "adjustment": adjustment,
        "timezone_storage": str(ts.dt.tz),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--feed", default="iex")
    parser.add_argument("--adjustment", default="split")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    entries = []
    missing = []
    for symbol in symbols:
        path = data_dir / f"{symbol.replace('/', '_')}-1d.feather"
        if not path.exists():
            missing.append(symbol)
            continue
        entries.append(describe(path, symbol, args.feed, args.adjustment))

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "data_dir": str(data_dir),
        "requested_range": [args.start, args.end],
        "calendar": "NYSE",
        "feed": args.feed,
        "adjustment": args.adjustment,
        "missing": missing,
        "symbols": entries,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 数据清单",
        "",
        f"生成时间：{payload['generated_at']}",
        f"数据目录：`{data_dir}`",
        f"请求区间：{args.start} 至 {args.end}",
        f"feed：{args.feed}；adjustment：{args.adjustment}；日历：NYSE",
        "",
        "| 标的 | 行数 | 首 session | 末 session | 大小 | sha256 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for e in entries:
        lines.append(
            f"| {e['symbol']} | {e['rows']} | {e['first_session']} | {e['last_session']} "
            f"| {e['size_bytes']} | `{e['sha256'][:16]}…` |"
        )
    if missing:
        lines += ["", f"缺失标的：{', '.join(missing)}"]
    lines += [
        "",
        "完整哈希与文件时间见配套 JSON。行情不进入 Git；本清单用于复现下载与核对版本。",
        "",
    ]
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(f"清单写入 {out_json} 与 {args.out_md}；标的 {len(entries)}，缺失 {len(missing)}")


if __name__ == "__main__":
    main()
