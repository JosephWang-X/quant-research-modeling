"""校验 Freqtrade 下载的股票日线：结构、数值、重复、日历缺口与异常波动。

设计要点（对应执行计划书 Task 6）：
- 使用 pandas-market-calendars 的 schedule()，按交易所真实 session 判断交易日。
- 原始时间戳先映射为纽约 session_date，再在 [start, end) 计分区间内检查；
  计分区间之前的数据视为预热，只做结构检查，不参与缺口统计。
- 机器结果写入 Markdown/JSON；人工解释单独放在 *-notes.md，脚本不覆盖。
- 空目录、空文件、缺少计划标的、未解释缺口均以非零状态退出。

用法：
    python scripts/check_data.py \
        --data-dir user_data/data/alpacastocks_split \
        --config user_data/configs/stocks.json \
        --extra-symbols SPY/USD,QQQ/USD \
        --start 2024-01-02 --end 2026-10-01 \
        --out-prefix reports/01-data-check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import numpy as np
import pandas_market_calendars as mcal


REQUIRED_COLUMNS = ["date", "open", "high", "low", "close", "volume"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pair_to_filename(pair: str) -> str:
    return pair.replace("/", "_")


def load_symbols(config_path: Path | None, extra: str) -> list[str]:
    symbols: list[str] = []
    if config_path is not None:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        symbols.extend(config.get("exchange", {}).get("pair_whitelist", []))
    if extra:
        symbols.extend(s.strip() for s in extra.split(",") if s.strip())
    # 去重并保持顺序
    return list(dict.fromkeys(symbols))


def load_allowlist(path: Path | None) -> set[tuple[str, date]]:
    """人工确认可以不存在的 (标的, session)，例如停牌或上市前。"""
    if path is None or not path.exists():
        return set()
    frame = pd.read_csv(path)
    expected = {"symbol", "session"}
    if not expected.issubset(frame.columns):
        raise SystemExit(f"白名单缺少列 {expected - set(frame.columns)}: {path}")
    return {
        (str(row.symbol), pd.Timestamp(row.session).date())
        for row in frame.itertuples(index=False)
    }


def check_one(
    path: Path,
    symbol: str,
    sessions: pd.DatetimeIndex,
    start: pd.Timestamp,
    end: pd.Timestamp,
    allow_missing: set[tuple[str, date]],
    min_preheat_bars: int = 0,
) -> dict:
    result: dict = {
        "symbol": symbol,
        "file": path.name,
        "hash": sha256_file(path),
        "rows": 0,
        "first_session": None,
        "last_session": None,
        "missing_sessions": [],
        "unexpected_sessions": [],
        "explicit_missing": [],
        "duplicate_sessions": [],
        "duplicate_timestamps": 0,
        "ohlc_errors": 0,
        "non_finite": 0,
        "non_positive_price": 0,
        "negative_volume": 0,
        "abnormal_returns": [],
        "errors": [],
        "warnings": [],
    }

    if path.stat().st_size == 0:
        result["errors"].append("文件为空")
        return result

    try:
        df = pd.read_feather(path)
    except Exception as exc:  # noqa: BLE001 - 需要把读取失败写进报告
        result["errors"].append(f"读取失败: {exc}")
        return result

    result["rows"] = len(df)
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        result["errors"].append(f"缺少列: {missing_cols}")
        return result
    if df.empty:
        result["errors"].append("文件没有数据行")
        return result

    ts = pd.to_datetime(df["date"], utc=True, errors="coerce")
    if ts.isna().any():
        result["errors"].append(f"无法解析的时间戳 {int(ts.isna().sum())} 个")
        return result
    if not ts.is_monotonic_increasing:
        result["errors"].append("时间未严格升序；滚动指标会失真")
    session_dates = pd.DatetimeIndex(ts.dt.tz_convert("America/New_York").dt.date)
    result["first_session"] = str(session_dates.min())
    result["last_session"] = str(session_dates.max())

    result["duplicate_timestamps"] = int(ts.duplicated().sum())
    dup_sessions = pd.Series(session_dates).duplicated()
    if dup_sessions.any():
        result["duplicate_sessions"] = sorted(
            {str(d) for d in session_dates[dup_sessions.to_numpy()]}
        )

    numeric = df[["open", "high", "low", "close", "volume"]].apply(
        pd.to_numeric, errors="coerce"
    )
    finite_arr = numeric.to_numpy(dtype="float64", na_value=float("nan"))
    result["non_finite"] = int((~np.isfinite(finite_arr)).sum())
    result["non_positive_price"] = int((numeric[["open", "high", "low", "close"]] <= 0).sum().sum())
    result["negative_volume"] = int((numeric["volume"] < 0).sum())

    ohlc_bad = (
        (numeric["high"] < numeric[["open", "close", "low"]].max(axis=1))
        | (numeric["low"] > numeric[["open", "close", "high"]].min(axis=1))
    )
    result["ohlc_errors"] = int(ohlc_bad.sum())

    session_index = pd.DatetimeIndex(session_dates)
    preheat_bars = int(pd.DatetimeIndex(session_index[session_index < start]).unique().size)
    if min_preheat_bars and preheat_bars < min_preheat_bars:
        result["errors"].append(
            f"预热有效交易日 {preheat_bars} 根，少于要求 {min_preheat_bars}"
        )
    # 只统计计分区间 [start, end)：预热数据不参与缺口判断。
    # 先按区间筛出文件里的全部 session，再分别计算缺口与非日历 session，
    # 不能先用日历过滤，否则周末/假日的多余 K 线会被漏掉。
    session_index = pd.DatetimeIndex(session_dates)
    in_range_mask = (session_index >= start) & (session_index < end)
    actual_in_range = pd.DatetimeIndex(session_index[in_range_mask]).unique()
    missing = sessions.difference(actual_in_range)
    unexpected = actual_in_range.difference(sessions)
    explained = [d for d in missing if (symbol, d.date()) in allow_missing]
    result["missing_sessions"] = [str(d.date()) for d in missing if (symbol, d.date()) not in allow_missing]
    result["unexpected_sessions"] = [str(d.date()) for d in unexpected]
    result["explicit_missing"] = [str(d.date()) for d in explained]

    # 异常单日涨跌：只做人工复核标记，不自动判坏数据
    close = numeric["close"].astype(float)
    ret = close.pct_change()
    abnormal = df.loc[ret.abs() > 0.30, "date"]
    result["abnormal_returns"] = [str(pd.Timestamp(d).date()) for d in abnormal]

    if result["duplicate_timestamps"]:
        result["errors"].append("存在重复时间戳")
    if result["duplicate_sessions"]:
        result["errors"].append("同一 session 有多根日线")
    if result["non_finite"]:
        result["errors"].append("存在非有限数值")
    if result["non_positive_price"]:
        result["errors"].append("存在非正价格")
    if result["negative_volume"]:
        result["errors"].append("存在负成交量")
    if result["ohlc_errors"]:
        result["errors"].append("OHLC 关系矛盾")
    if result["missing_sessions"]:
        result["errors"].append(f"计分区间缺少 {len(result['missing_sessions'])} 个 session")
    if result["unexpected_sessions"]:
        result["errors"].append(f"计分区间出现 {len(result['unexpected_sessions'])} 个非日历 session")
    if result["abnormal_returns"]:
        result["warnings"].append(f"|日涨跌|>30% {len(result['abnormal_returns'])} 次，需人工解释")

    return result


def render_markdown(results: list[dict], start: str, end: str) -> str:
    lines = [
        "# 日线数据校验报告（自动生成）",
        "",
        f"计分区间: [{start}, {end})，交易所日历: NYSE",
        "",
        "| 标的 | 行数 | 首 session | 末 session | 缺口 | 非日历 session | 重复 | OHLC 矛盾 | 异常波动 | 结论 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in results:
        conclusion = "通过" if not r["errors"] else "失败"
        lines.append(
            f"| {r['symbol']} | {r['rows']} | {r['first_session']} | {r['last_session']} | "
            f"{len(r['missing_sessions'])} | {len(r['unexpected_sessions'])} | "
            f"{r['duplicate_timestamps'] + len(r['duplicate_sessions'])} | "
            f"{r['ohlc_errors']} | {len(r['abnormal_returns'])} | {conclusion} |"
        )
    lines += [
        "",
        "## 明细",
        "",
    ]
    for r in results:
        lines.append(f"### {r['symbol']}")
        lines.append("")
        lines.append(f"- 文件: `{r['file']}`，sha256: `{r['hash']}`")
        for err in r["errors"]:
            lines.append(f"- 错误: {err}")
        for warn in r["warnings"]:
            lines.append(f"- 待复核: {warn}")
        if r["missing_sessions"]:
            lines.append(f"- 未解释缺口: {', '.join(r['missing_sessions'][:30])}")
        if r["explicit_missing"]:
            lines.append(f"- 白名单解释的缺口: {', '.join(r['explicit_missing'][:30])}")
        lines.append("")
    lines += [
        "## 人工解释",
        "",
        "异常波动与白名单的逐条解释请写在配套的 `*-notes.md` 中，本文件会被重新生成覆盖。",
        "",
    ]
    return "\n".join(lines)


def schedule_session_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """把交易所 schedule 索引统一成纽约日期；兼容 tz-aware 与 tz-naive 两种返回。"""
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("America/New_York")
    return pd.DatetimeIndex(sorted(set(idx.date)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--config", default="user_data/configs/stocks.json")
    parser.add_argument("--extra-symbols", default="SPY/USD,QQQ/USD")
    parser.add_argument("--timeframe", default="1d")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True, help="半开区间终点，不含当日")
    parser.add_argument("--allow-missing", default=None)
    parser.add_argument("--min-preheat-bars", type=int, default=0)
    parser.add_argument("--out-prefix", default="reports/01-data-check")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"数据目录不存在: {data_dir}", file=sys.stderr)
        return 2

    config_path = Path(args.config)
    if not config_path.exists():
        if args.config != "user_data/configs/stocks.json":
            print(f"指定的配置文件不存在: {config_path}", file=sys.stderr)
            return 2
        print(f"警告: 默认配置不存在 {args.config}，只检查 --extra-symbols", file=sys.stderr)
        config_path = None
    symbols = load_symbols(config_path, args.extra_symbols)
    if not symbols:
        print("没有可检查的标的", file=sys.stderr)
        return 2

    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(start_date=args.start, end_date=args.end)
    sessions = schedule_session_dates(schedule.index)
    # schedule 的 end_date 是含当日；本项目计分区间是半开 [start, end)
    start_ts, end_ts = pd.Timestamp(args.start), pd.Timestamp(args.end)
    sessions = sessions[(sessions >= start_ts) & (sessions < end_ts)]
    if len(sessions) == 0:
        print("计分区间内没有交易日", file=sys.stderr)
        return 2

    allow_missing = load_allowlist(Path(args.allow_missing)) if args.allow_missing else set()

    results = []
    missing_files = []
    for symbol in symbols:
        path = data_dir / f"{pair_to_filename(symbol)}-{args.timeframe}.feather"
        if not path.exists():
            missing_files.append(symbol)
            continue
        results.append(
            check_one(
                path,
                symbol,
                sessions,
                pd.Timestamp(args.start),
                pd.Timestamp(args.end),
                allow_missing,
                args.min_preheat_bars,
            )
        )

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "start": args.start,
        "end": args.end,
        "calendar": "NYSE",
        "sessions_in_range": len(sessions),
        "missing_files": missing_files,
        "results": results,
    }
    out_prefix.with_suffix(".json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    out_prefix.with_suffix(".md").write_text(
        render_markdown(results, args.start, args.end), encoding="utf-8"
    )

    failed = [r for r in results if r["errors"]]
    print(f"检查标的: {len(symbols)}，文件缺失: {len(missing_files)}，失败: {len(failed)}")
    if missing_files:
        print(f"缺少文件: {missing_files}", file=sys.stderr)
    for r in failed:
        print(f"{r['symbol']}: {'; '.join(r['errors'])}", file=sys.stderr)

    if missing_files:
        return 1
    if not results:
        return 2
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
