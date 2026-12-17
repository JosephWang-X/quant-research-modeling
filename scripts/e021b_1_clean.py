"""E021B-1：行情清洗（仅在本地 user_data 数据上执行，不改源码/原始下载清单）。

清洗规则 v1：删除 ``volume <= 0`` 的行情行。

理由：Alpaca 对“代码尚未生效/已失效”的 ticker 会返回占位行——价格常数、成交量为 0（例如
FI 在 2023-06-07 之前是 3.15 美元常数占位，随后拼接真实 Reuters/Fiserv 行情，造成 +3575% 假跳空，
并让标的提前满足 252 日 eligibility）。这些行没有可成交意义，保留会污染预热与资格判断。
真实停牌在本研究窗口内的成员中只出现过 PARA（已整只排除），删零量不会引入新的成员期空洞。

输出：
- 原地改写 ``<data-dir>/*-1d.feather``（规则幂等，重复执行不重复删除）；
- ``<data-dir>/cleaning_manifest.json``：逐文件清洗前后行数/SHA256/被删区间与行数。

用法：
    python scripts/e021b_1_clean.py --data-dir user_data/data/sp500_sip_split
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "user_data/data/sp500_sip_split"))
    parser.add_argument("--manifest", default=None)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    paths = sorted(data_dir.glob("*-1d.feather"))
    if not paths:
        raise SystemExit(f"no feather files under {data_dir}")

    items: list[dict] = []
    changed = 0
    for path in paths:
        symbol = path.name[: -len("-1d.feather")]
        before = pd.read_feather(path)
        before_sha = sha256_file(path)
        keep = before[before["volume"] > 0].copy().reset_index(drop=True)
        dropped = before[before["volume"] <= 0]
        record: dict = {
            "symbol": symbol,
            "rows_before": int(len(before)),
            "rows_after": int(len(keep)),
            "rows_dropped": int(len(dropped)),
            "sha256_before": before_sha,
        }
        if len(dropped):
            dropped_sessions = pd.to_datetime(dropped["date"], utc=True).dt.date
            record["dropped_range"] = [str(dropped_sessions.min()), str(dropped_sessions.max())]
            keep.to_feather(path)
            record["sha256_after"] = sha256_file(path)
            changed += 1
        else:
            record["sha256_after"] = before_sha
        items.append(record)

    manifest = {
        "experiment": "E021B-1",
        "rule": "drop rows with volume <= 0 (ticker placeholder / no-trade bars cannot be executed)",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "data_dir": str(data_dir),
        "files": len(items),
        "files_changed": changed,
        "rows_before": sum(item["rows_before"] for item in items),
        "rows_after": sum(item["rows_after"] for item in items),
        "items": items,
    }
    manifest_path = Path(args.manifest) if args.manifest else data_dir / "cleaning_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        json.dumps(
            {
                "files": manifest["files"],
                "files_changed": manifest["files_changed"],
                "rows_before": manifest["rows_before"],
                "rows_after": manifest["rows_after"],
            },
            ensure_ascii=False,
        )
    )
    for item in items:
        if item["rows_dropped"]:
            print(f"  {item['symbol']}: -{item['rows_dropped']} rows ({item.get('dropped_range')})")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
