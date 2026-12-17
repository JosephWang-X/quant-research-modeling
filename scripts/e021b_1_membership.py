"""E021B-1：从社区 S&P 500 历史成分表生成 PIT（point-in-time）成员快照与待下载标的并集。

数据来源（只读、不采购）：
    fja05680/sp500 — "S&P 500 Historical Components & Changes (Updated).csv"
    该文件每行是一个成分变更日 + 当日完整成分列表；逐 session 取"最近一次变更日 ≤ session"
    的列表即得该 session 当时可见的成分。来源与许可限制见报告 34。

产出（默认写到 user_data/data/sp500_membership/，该目录不入 Git）：
    membership_by_session.feather   列：session、symbol、source_effective；含计分首日前一交易日
    symbols_union.txt               [preheat_start, end) 内出现过的全部标的（下载并集）
    membership_manifest.json        来源、文件哈希、覆盖与校验指标、输出文件哈希

用法：
    python scripts/e021b_1_membership.py \
        --csv user_data/data/sp500_membership/sp500_historical_components.csv \
        --start 2024-01-02 --end 2026-10-01 --preheat-start 2022-01-03
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = REPO_ROOT / "user_data/data/sp500_membership"
SOURCE_URL = (
    "https://raw.githubusercontent.com/fja05680/sp500/master/"
    "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv"
)
SOURCE_REPO = "https://github.com/fja05680/sp500"
# 数据质量排除：PARA 的 Alpaca split-adjusted 序列价格量纲异常（split 调整把价格 ×10000、成交量 ÷10000；
# raw 序列与该因子一致，说明是供应商公司行动数据问题）。窗口内 24 个成员 session 成交量 0，
# 2026-11-16 实测三个策略对该标的不产生任何成交；为避免截面价格/排名被污染，排除出运行池并在报告中披露。
DATA_QUALITY_EXCLUSIONS = {
    "PARA": "Alpaca split 调整后价格量纲异常（×10000），窗口内 24 个成员 session 零成交量；见报告34 §4.1。"
}
LICENSE_NOTE = (
    "MIT License（Copyright (c) 2019-2020 Farrell J. Aultman，2026-11-16 通过 GitHub API/LICENSE 核验）。"
    "数据为社区维护的 S&P 500 历史成分清单，源自 Andreas Clenow《Trading Evolved》原始清单与 Wikipedia 变更；"
    "不是 S&P DJI 官方成分数据，使用需署名并披露来源与准确性限制。"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def nyse_sessions(start: str, end: str) -> list[pd.Timestamp]:
    import pandas_market_calendars as mcal

    calendar = mcal.get_calendar("NYSE")
    schedule = calendar.schedule(start_date=start, end_date=end)
    return [pd.Timestamp(day).normalize() for day in schedule.index]


def load_change_rows(csv_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(csv_path)
    if list(frame.columns[:2]) != ["date", "tickers"]:
        raise SystemExit(f"unexpected columns: {list(frame.columns)}")
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    if frame["date"].duplicated().any():
        raise SystemExit("duplicate change dates in source csv")
    frame = frame.sort_values("date").reset_index(drop=True)
    frame["members"] = frame["tickers"].map(lambda text: tuple(s.strip() for s in str(text).split(",") if s.strip()))
    return frame[["date", "members"]]


def members_at(change_dates: list[pd.Timestamp], change_members: list[tuple[str, ...]], session: pd.Timestamp) -> tuple[str, ...]:
    index = pd.Series(change_dates).searchsorted(session, side="right") - 1
    if index < 0:
        return ()
    return change_members[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", default=str(DEFAULT_DIR / "sp500_historical_components.csv"))
    parser.add_argument("--start", default="2024-01-02")
    parser.add_argument("--end", default="2026-10-01", help="排他上界")
    parser.add_argument("--preheat-start", default="2022-01-03")
    parser.add_argument("--out-dir", default=str(DEFAULT_DIR))
    parser.add_argument("--official-changes", help="社区源末次变更之后已核实的官方调仓 JSON")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    changes = load_change_rows(csv_path)
    change_dates = list(changes["date"])
    change_members = list(changes["members"])
    official_changes = []
    if args.official_changes:
        official_changes = json.loads(Path(args.official_changes).read_text(encoding="utf-8"))
    for change in official_changes:
        date = pd.Timestamp(change["effective"])
        added, removed = set(change["add"]), set(change["remove"])
        prior = set(change_members[-1])
        if date <= change_dates[-1] or not change["source"] or added & prior or not removed <= prior:
            raise SystemExit(f"官方调仓与输入快照冲突: {change}")
        change_dates.append(date)
        change_members.append(tuple(sorted(prior - removed | added)))

    start, end = pd.Timestamp(args.start).normalize(), pd.Timestamp(args.end).normalize()
    preheat_start = pd.Timestamp(args.preheat_start).normalize()

    # 1) 窗口内逐 session 的 PIT 成员
    sessions = nyse_sessions(str(start.date()), str((end - pd.Timedelta(days=1)).date()))
    from bisect import bisect_right

    seed = nyse_sessions(str((start - pd.Timedelta(days=14)).date()), str((start - pd.Timedelta(days=1)).date()))[-1]
    rows: list[tuple[str, str, str]] = []
    member_counts: dict[str, int] = {}
    for session in (seed, *sessions):
        idx = bisect_right(change_dates, session) - 1
        if idx < 0:
            raise SystemExit(f"缺少 {session.date()} 当时可见的成员快照")
        members = change_members[idx]
        if session >= start:
            member_counts[str(session.date())] = len(members)
        source_effective = str(change_dates[idx].date())
        rows.extend((str(session.date()), symbol, source_effective) for symbol in members)
    membership = pd.DataFrame(rows, columns=["session", "symbol", "source_effective"])

    # 2) 下载并集：[preheat_start, end) 内任一 session 的成员（含变更日进入的标的）
    union: set[str] = set(members_at(change_dates, change_members, preheat_start)) | set(
        members_at(change_dates, change_members, seed)
    )
    for date, members in zip(change_dates, change_members):
        if preheat_start <= date < end:
            union.update(members)
    union_sorted = sorted(union)
    run_symbols = sorted(symbol for symbol in union if symbol not in DATA_QUALITY_EXCLUSIONS)

    # 3) 校验：窗口首末快照、成员数范围、已知当前成分抽查
    first_session, last_session = str(sessions[0].date()), str(sessions[-1].date())
    last_change = str(changes["date"].iloc[-1].date())
    spot = {}
    for symbol in ("AAPL", "MSFT", "NVDA", "BRK.B"):
        spot[symbol] = symbol in members_at(change_dates, change_members, pd.Timestamp(last_session))
    counts = sorted(member_counts.values())

    membership_path = out_dir / "membership_by_session.feather"
    membership.to_feather(membership_path)
    union_path = out_dir / "symbols_union.txt"
    union_path.write_text("\n".join(union_sorted) + "\n", encoding="utf-8", newline="\n")
    run_symbols_path = out_dir / "symbols_run.txt"
    run_symbols_path.write_text("\n".join(run_symbols) + "\n", encoding="utf-8", newline="\n")

    provenance_path = csv_path.parent / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.is_file() else {}

    manifest = {
        "experiment": "E021B-1",
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "source": {
            "repo": SOURCE_REPO,
            "url": SOURCE_URL,
            "file": str(csv_path),
            "sha256": sha256_file(csv_path),
            "size_bytes": csv_path.stat().st_size,
            "csv_rows": int(len(changes)),
            "first_change_date": str(changes["date"].iloc[0].date()),
            "last_change_date": last_change,
            "license_note": LICENSE_NOTE,
            "repo_license": (provenance.get("repo") or {}).get("license"),
            "repo_pushed_at": (provenance.get("repo") or {}).get("pushed_at"),
            "file_commit": provenance.get("file_commit"),
        },
        "window": {
            "start": str(start.date()),
            "end_exclusive": str(end.date()),
            "preheat_start": str(preheat_start.date()),
        },
        "membership": {
            "sessions": len(sessions),
            "signal_seed_session": str(seed.date()),
            "first_session": first_session,
            "last_session": last_session,
            "rows": int(len(membership)),
            "members_min": counts[0] if counts else 0,
            "members_max": counts[-1] if counts else 0,
            "members_median": float(pd.Series(counts).median()) if counts else 0.0,
            "members_first_session": member_counts[first_session],
            "members_last_session": member_counts[last_session],
            "spot_check_last_session": spot,
            "output": str(membership_path),
            "output_sha256": sha256_file(membership_path),
        },
        "download_universe": {
            "symbols": len(union_sorted),
            "file": str(union_path),
            "file_sha256": sha256_file(union_path),
        },
        "run_universe": {
            "symbols": len(run_symbols),
            "file": str(run_symbols_path),
            "file_sha256": sha256_file(run_symbols_path),
            "excluded": DATA_QUALITY_EXCLUSIONS,
        },
        "validation": {
            "source_cutoff_before_window_end": last_change < str((end - pd.Timedelta(days=1)).date()),
            "official_changes": official_changes,
            "last_source_effective": str(change_dates[-1].date()),
            "note": "使用原社区版本与指定的官方变更，覆盖范围须结合独立核对证据。",
        },
    }
    (out_dir / "membership_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
