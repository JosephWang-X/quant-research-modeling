"""生成可追溯的月末旧版成分板块快照。"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


SECTOR_ETF = {
    "Communication Services": "XLC", "Consumer Discretionary": "XLY", "Consumer Staples": "XLP",
    "Energy": "XLE", "Financials": "XLF", "Health Care": "XLV", "Industrials": "XLI",
    "Materials": "XLB", "Real Estate": "XLRE", "Information Technology": "XLK", "Utilities": "XLU",
}
WIKI = "https://en.wikipedia.org/w/api.php"


def wiki_query(**params) -> dict:
    query = urlencode({"action": "query", "prop": "revisions", "format": "json", "formatversion": 2, **params})
    request = Request(f"{WIKI}?{query}", headers={"User-Agent": "QuantResearch/1.0 (historical sector research)"})
    with urlopen(request, timeout=45) as response:
        payload = json.load(response)
    if "error" in payload:
        raise ValueError(payload["error"])
    return payload


def extract_sectors(wikitext: str) -> dict[str, str]:
    start = re.search(r'^\{\|[^\n]*\bid=["\']?constituents\b', wikitext, flags=re.M)
    if not start:
        raise ValueError("成分表 id 不存在")
    table = wikitext[start.end():].split("\n|}", 1)[0]
    table = re.sub(r"<ref\b[^>]*?/>|<ref\b.*?</ref>|<!--.*?-->", "", table, flags=re.S | re.I)
    pattern = re.compile(r"(?:^\|\s*|\|\|\s*)(" + "|".join(SECTOR_ETF) + r")(?=\s*(?:\|\||$))", re.M)
    mapping = {}
    for row in re.split(r"^\|-[^\n]*\n", table, flags=re.M):
        sector = pattern.search(row)
        if not sector:
            continue
        first_cell = re.split(r"\n\||\|\|", row.strip().lstrip("|"), maxsplit=1)[0].strip()
        symbol = first_cell
        if symbol.startswith("{{") or symbol.startswith("[["):
            symbol = symbol[2:-2].split("|")[-1].strip()
        symbol = symbol.replace("-", ".")
        if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,7}", symbol) or symbol in mapping:
            raise ValueError(f"无法唯一识别旧版成分代码: {first_cell}")
        mapping[symbol] = SECTOR_ETF[sector.group(1)]
    if not 495 <= len(mapping) <= 510 or set(mapping.values()) != set(SECTOR_ETF.values()):
        raise ValueError(f"成分表提取覆盖异常: {len(mapping)}")
    return mapping


def snapshot_after(cutoff: str, published: str) -> str:
    """按纽约日期取首次可用日，保留一个自然日延迟；执行时再对齐交易日。"""
    published_day = pd.Timestamp(published).tz_convert("America/New_York").date()
    return (max(date.fromisoformat(cutoff), published_day) + timedelta(days=1)).isoformat()


def fetch_revision_group(revision_ids: list[int]) -> list[dict]:
    response = wiki_query(revids="|".join(map(str, revision_ids)), rvprop="ids|timestamp|content", rvslots="main")
    revisions = [revision for page in response["query"]["pages"] for revision in page["revisions"]]
    if {rev["revid"] for rev in revisions} != set(revision_ids):
        raise ValueError("修订正文与请求清单不符")
    return revisions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-month-end", default="2023-11-30")
    parser.add_argument("--last-month-end", default="2026-08-31")
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    cutoffs = pd.date_range(args.first_month_end, args.last_month_end, freq="ME").strftime("%Y-%m-%d").tolist()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    metadata = []
    continuation = {}
    while True:
        response = wiki_query(titles="List of S&P 500 companies", rvstart=cutoffs[-1] + "T23:59:59Z",
                              rvend=(date.fromisoformat(cutoffs[0]) - timedelta(days=55)).isoformat() + "T00:00:00Z",
                              rvlimit=500, rvprop="ids|timestamp", **continuation)
        metadata.extend(response["query"]["pages"][0]["revisions"])
        continuation = response.get("continue")
        if not continuation:
            break
    selected = {day: next(rev for rev in metadata if rev["timestamp"][:10] <= day) for day in cutoffs}
    ids = sorted({rev["revid"] for rev in selected.values()})
    by_id = {}
    print(f"已定位 {len(ids)} 份旧版成分表", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = [ids[i:i+5] for i in range(0, len(ids), 5)]
        for revisions in pool.map(fetch_revision_group, groups):
            for rev in revisions:
                content = rev["slots"]["main"]["content"]
                (args.out_dir / f"{rev['revid']}.wiki").write_bytes(content.encode("utf-8"))
                by_id[rev["revid"]] = {"sectors": extract_sectors(content),
                                       "sha256": hashlib.sha256(content.encode("utf-8")).hexdigest()}
    rows = [{"cutoff": day, "revision_id": rev["revid"], "published_at": rev["timestamp"],
             "available_on": snapshot_after(day, rev["timestamp"]),
             "source": f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}",
             **by_id[rev["revid"]]} for day, rev in selected.items()]
    with (args.out_dir / "snapshots.json").open("x", encoding="utf-8") as stream:
        json.dump(rows, stream, ensure_ascii=False, indent=2)
    print(f"已保存 {len(rows)} 个按月末可用的历史板块快照", flush=True)


if __name__ == "__main__":
    main()
