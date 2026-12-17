"""对照 IEX 与 SIP 日线，量化 feed 对价格、成交量与信号的影响。

用法：
    python scripts/compare_feeds.py \
        --iex-dir user_data/data/alpacastocks_iex_split \
        --sip-dir user_data/data/alpacastocks_sip_split \
        --symbols SPY/USD,AAPL/USD,NVDA/USD,AMD/USD \
        --start 2022-01-03 --end 2026-09-30 \
        --out-json reports/17-feed-comparison.json \
        --out-md reports/17-feed-comparison.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


LIQUIDITY_THRESHOLD = 20_000_000


def load(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_feather(path)
    df["session"] = (
        pd.to_datetime(df["date"], utc=True)
        .dt.tz_convert("America/New_York")
        .dt.normalize()
        .dt.tz_localize(None)
    )
    df = df.sort_values("session").set_index("session")
    return df.loc[(df.index >= start) & (df.index < end), ["open", "high", "low", "close", "volume"]]


def compare_symbol(
    symbol: str, iex: pd.DataFrame, sip: pd.DataFrame
) -> dict:
    joined = iex.add_suffix("_iex").join(sip.add_suffix("_sip"), how="inner")
    result = {
        "symbol": symbol,
        "iex_sessions": len(iex),
        "sip_sessions": len(sip),
        "overlap_sessions": len(joined),
        "only_iex": [str(d.date()) for d in iex.index.difference(sip.index)][:10],
        "only_sip": [str(d.date()) for d in sip.index.difference(iex.index)][:10],
    }
    if joined.empty:
        return result

    close_diff_bps = (joined["close_sip"] / joined["close_iex"] - 1) * 10000
    open_diff_bps = (joined["open_sip"] / joined["open_iex"] - 1) * 10000
    high_diff_bps = (joined["high_sip"] / joined["high_iex"] - 1) * 10000
    low_diff_bps = (joined["low_sip"] / joined["low_iex"] - 1) * 10000
    volume_ratio = joined["volume_sip"] / joined["volume_iex"]

    dollar_iex = (iex["close"] * iex["volume"]).rolling(20).mean().reindex(joined.index)
    dollar_sip = (sip["close"] * sip["volume"]).rolling(20).mean().reindex(joined.index)
    liquid_iex = dollar_iex >= LIQUIDITY_THRESHOLD
    liquid_sip = dollar_sip >= LIQUIDITY_THRESHOLD

    spike_iex = (iex["volume"] >= 1.5 * iex["volume"].shift(1).rolling(20).mean()).reindex(joined.index)
    spike_sip = (sip["volume"] >= 1.5 * sip["volume"].shift(1).rolling(20).mean()).reindex(joined.index)

    result.update(
        {
            "close_diff_bps_median": float(close_diff_bps.median()),
            "close_diff_bps_p95": float(close_diff_bps.abs().quantile(0.95)),
            "close_diff_bps_max_abs": float(close_diff_bps.abs().max()),
            "close_diff_gt_1bp_days": int((close_diff_bps.abs() > 1).sum()),
            "close_diff_gt_10bp_days": int((close_diff_bps.abs() > 10).sum()),
            "open_diff_bps_median": float(open_diff_bps.median()),
            "high_diff_bps_median": float(high_diff_bps.median()),
            "low_diff_bps_median": float(low_diff_bps.median()),
            "volume_ratio_median": float(volume_ratio.median()),
            "volume_ratio_p05": float(volume_ratio.quantile(0.05)),
            "volume_ratio_p95": float(volume_ratio.quantile(0.95)),
            "liquidity_mismatch_days": int((liquid_iex != liquid_sip).sum()),
            "spike_mismatch_days": int((spike_iex != spike_sip).sum()),
            "spike_iex_days": int(spike_iex.sum()),
            "spike_sip_days": int(spike_sip.sum()),
        }
    )
    top = close_diff_bps.abs().sort_values(ascending=False).head(5)
    result["largest_close_diff_dates"] = [
        {"session": str(idx.date()), "bps": float(close_diff_bps.loc[idx])} for idx in top.index
    ]
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iex-dir", required=True)
    parser.add_argument("--sip-dir", required=True)
    parser.add_argument("--symbols", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args()

    start, end = pd.Timestamp(args.start), pd.Timestamp(args.end)
    symbols = [s.strip() for s in args.symbols.split(",") if s.strip()]
    results = []
    for symbol in symbols:
        filename = f"{symbol.replace('/', '_')}-1d.feather"
        iex_path = Path(args.iex_dir) / filename
        sip_path = Path(args.sip_dir) / filename
        if not iex_path.exists() or not sip_path.exists():
            results.append({"symbol": symbol, "error": "缺少 IEX 或 SIP 文件"})
            continue
        results.append(compare_symbol(symbol, load(iex_path, start, end), load(sip_path, start, end)))

    payload = {
        "start": args.start,
        "end": args.end,
        "iex_dir": args.iex_dir,
        "sip_dir": args.sip_dir,
        "liquidity_threshold": LIQUIDITY_THRESHOLD,
        "symbols": results,
    }
    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# IEX / SIP 行情口径对照",
        "",
        f"区间：{args.start} 至 {args.end}；流动性阈值：{LIQUIDITY_THRESHOLD:,} 美元（20 日均额）。",
        "",
        "| 标的 | 重叠 session | close 中位差 bps | close 差 >10bp 天数 | 成交量中位比 | 流动性判定不一致 | 放量信号不一致 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in results:
        if "error" in r:
            lines.append(f"| {r['symbol']} | — | — | — | — | — | {r['error']} |")
            continue
        lines.append(
            f"| {r['symbol']} | {r['overlap_sessions']} | {r['close_diff_bps_median']:.2f} "
            f"| {r['close_diff_gt_10bp_days']} | {r['volume_ratio_median']:.2f} "
            f"| {r['liquidity_mismatch_days']} | {r['spike_mismatch_days']} |"
        )
    lines += [
        "",
        "## 说明",
        "",
        "- close 差以 bps 计：`(SIP / IEX - 1) × 10000`。",
        "- 成交量比 = SIP / IEX；IEX 是单交易所口径，SIP 是全市场。",
        "- 流动性判定与放量信号按各自序列的 20 日均额/均量计算，再按 session 对齐比较。",
        "- 完整字段与最大差异日期见配套 JSON。",
        "",
    ]
    Path(args.out_md).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
