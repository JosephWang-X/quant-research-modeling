"""用同一突破规则验证 J Law 风格的板块与龙头筛选。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import pandas as pd

import strategy_engine as eng
from e021b_1_acceptance import validate_run
from str03_sector_data import SECTOR_ETF, snapshot_after


# 公开公告已在月初给出调仓及板块，分类从指数生效日才开始使用。
SEPTEMBER_ADDITIONS = {"BE": "XLI", "ILMN": "XLV", "P": "XLK"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sector_history(snapshots: list[dict], sessions: list[pd.Timestamp]) -> dict[pd.Timestamp, dict[str, str]]:
    ordered = sorted(snapshots, key=lambda row: row["available_on"])
    output = {}
    active = {}
    i = 0
    for session in sorted(sessions):
        while i < len(ordered) and pd.Timestamp(ordered[i]["available_on"]) <= session:
            active = ordered[i]["sectors"]
            i += 1
        if pd.Timestamp("2026-09-21") <= session <= pd.Timestamp("2026-09-30"):
            output[session] = {**active, **SEPTEMBER_ADDITIONS}
        else:
            output[session] = active
    return output


def market_filters(close: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    sectors = sorted(SECTOR_ETF.values())
    sector_return = close[sectors].pct_change(63, fill_method=None)
    # 列按代码升序，相同收益时按代码确定次序。
    top_three = sector_return.rank(axis=1, method="first", ascending=False).le(3)
    ready = sector_return.notna().all(axis=1)
    market = (close["SPY"] > close["SPY"].rolling(200).mean()) & ready
    return market, top_three


class SectorScreen:
    max_sector_weight = 0.30

    def __init__(self, sectors: dict, market: pd.Series, top_three: pd.DataFrame, require_leaders: bool):
        self.sectors = sectors
        self.market = market
        self.top_three = top_three
        self.require_leaders = require_leaders
        self.stats: dict[str, int] = {}

    def sector(self, date: pd.Timestamp, symbol: str) -> str | None:
        return self.sectors.get(date, {}).get(symbol)

    def filter_entries(self, features: dict[str, pd.DataFrame], membership: pd.DataFrame) -> None:
        sessions = pd.DatetimeIndex(sorted(self.sectors))
        labels = pd.DataFrame.from_dict(self.sectors, orient="index").reindex(index=sessions, columns=features)
        active = membership.reindex(index=sessions, columns=features, fill_value=False)
        scores = pd.DataFrame({s: f["ret126"].where(f["eligible"]) for s, f in features.items()}).reindex(sessions).where(active)
        signal = pd.DataFrame({s: f["entry_signal"] for s, f in features.items()}).reindex(sessions).eq(True)
        covered = signal & labels.notna()
        market = covered.mul(self.market.reindex(sessions, fill_value=False), axis=0).astype(bool)
        kept = market
        top_count = leader_count = int(market.to_numpy().sum())
        if self.require_leaders:
            top = pd.DataFrame(False, index=sessions, columns=features)
            leaders = top.copy()
            for etf in SECTOR_ETF.values():
                in_sector = labels.eq(etf)
                permitted_date = self.top_three[etf].reindex(sessions, fill_value=False)
                top |= in_sector.mul(permitted_date, axis=0).astype(bool)
                ranks = scores.where(in_sector).rank(axis=1, ascending=False, pct=True)
                leaders |= ranks.le(0.20)
            in_top = market & top
            kept = in_top & leaders
            top_count, leader_count = int(in_top.to_numpy().sum()), int(kept.to_numpy().sum())
        self.stats = {"raw_breakout_signals": int(signal.to_numpy().sum()),
                      "covered_signals": int(covered.to_numpy().sum()),
                      "passed_market": int(market.to_numpy().sum()),
                      "passed_top_sectors": top_count, "passed_leaders": leader_count}
        for symbol, frame in features.items():
            frame["entry_signal"] &= kept[symbol].reindex(frame.index, fill_value=False)
            frame["entry_prev"] = frame["entry_signal"].shift(1, fill_value=False)


def annual_returns(result: dict) -> dict:
    daily = pd.DataFrame(result["daily"])
    prior = result["metrics"]["initial_cash"]
    out = {}
    for year, group in daily.groupby(daily["session"].str[:4]):
        last = group["nav"].iloc[-1]
        out[year] = {"return": last / prior - 1, "exposure": float((group["stock"] / group["nav"]).mean()),
                     "closed_trades": sum(row["side"] == "sell" and row["session"].startswith(year) for row in result["orders"])}
        prior = last
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", required=True, type=Path, help="E021B-1 验收目录")
    parser.add_argument("--etf-dir", required=True, type=Path)
    parser.add_argument("--snapshots", required=True, type=Path)
    parser.add_argument("--cash-actions", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)

    reference = read_json(args.base_dir / "BASE-03.json")
    acceptance = read_json(args.base_dir / "acceptance.json")
    reference_files = acceptance["result_files"]
    expected_ref = next(value["sha256"] for key, value in reference_files.items()
                        if key.replace("\\", "/").endswith("/BASE-03.json"))
    if sha256(args.base_dir / "BASE-03.json") != expected_ref:
        raise ValueError("突破基线的哈希与验收结果不符")
    start, end = pd.Timestamp(reference["start"]), pd.Timestamp(reference["end"])
    membership_path = args.base_dir / "membership/membership_by_session.feather"
    membership = eng.load_membership(membership_path)
    symbols = (args.base_dir / "membership/symbols_run.txt").read_text(encoding="utf-8").splitlines()
    price_dir = args.base_dir / "prices"
    inputs = eng.input_fingerprints(price_dir, symbols, membership_path, args.cash_actions)
    if {k: v for k, v in inputs.items() if k != "engine_sha256"} != {
        k: v for k, v in reference["inputs"].items() if k != "engine_sha256"
    }:
        raise ValueError("股票行情、成员或公司行动与原突破基线不符")

    etfs = ["SPY", *SECTOR_ETF.values()]
    etf_files = read_json(args.etf_dir / "manifest.json")
    expected = {quote["symbol"]: quote["sha256"] for quote in etf_files["quotes"]}
    if (etf_files["feed"], etf_files["adjustment"]) != ("sip", "split") or any(
        sha256(args.etf_dir / f"{ticker}-1d.feather") != expected[ticker] for ticker in etfs
    ):
        raise ValueError("市场或板块行情哈希、来源不符")
    close = pd.DataFrame({s: df["close"] for s, df in eng.load_frames(args.etf_dir, etfs, start, end).items()})
    market, top = market_filters(close)
    snapshots = read_json(args.snapshots)
    for row in snapshots:
        if row["available_on"] != snapshot_after(row["cutoff"], row["published_at"]) or sha256(
            args.snapshots.parent / f"{row['revision_id']}.wiki"
        ) != row["sha256"]:
            raise ValueError("旧版板块证据日期或哈希不符")
    sectors = sector_history(snapshots, list(membership))
    date_keys = [day for day in sorted(membership) if start <= day < end]
    covered = [len(membership[day] & sectors[day].keys()) for day in date_keys]
    total = [len(membership[day]) for day in date_keys]
    missing = Counter(symbol for day in date_keys for symbol in membership[day] - sectors[day].keys())
    inputs.update(etf_sha256=expected, sector_snapshots_sha256=sha256(args.snapshots), sector_script_sha256=sha256(Path(__file__)))

    frames = eng.load_frames(price_dir, symbols, start, end)
    closes = {s: (f.index.strftime("%Y-%m-%d").tolist(), f["close"].tolist()) for s, f in frames.items()}
    member_lookup = {str(day.date()): names for day, names in membership.items()}
    date_strings = [str(day.date()) for day in date_keys]
    actions = {name: eng.CashAction(**record) for name, record in read_json(args.cash_actions).items()}
    runs = {}
    for label, use_sector in (("matched_control", False), ("str03", True)):
        print(f"开始回测 {label}", flush=True)
        screen = SectorScreen(sectors, market, top, require_leaders=use_sector)
        result = eng.run(frames, eng.StrategyConfig(label, use_filters=False), start, end,
                         membership=membership, corporate_actions=actions, sector_screen=screen)
        result["inputs"] = inputs
        result["signal_funnel"] = screen.stats
        validate_run(result, inputs, date_strings, closes, member_lookup)
        max_weight = max((order["sector_day_open_weight"] for order in result["orders"] if order["side"] == "buy"), default=0)
        if max_weight > screen.max_sector_weight + 1e-9:
            raise ValueError(f"开盘板块预算超额: {max_weight}")
        runs[label] = result
        (args.out_dir / f"{label}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(label, result["metrics"], flush=True)

    a, b = (runs[name]["metrics"] for name in ("matched_control", "str03"))
    exposure_ratio = b["avg_market_exposure"] / a["avg_market_exposure"] if a["avg_market_exposure"] else 0
    # 只把对照缩小到试验臂的实际平均暴露，保留这个事后对比的诊断身份。
    exposure_check = None
    if 0 < exposure_ratio <= 1:
        series = pd.Series([a["initial_cash"], *[row["nav"] for row in runs["matched_control"]["daily"]]])
        scaled = (1 + series.pct_change().dropna() * exposure_ratio).cumprod()
        drawdown = (scaled / scaled.cummax().clip(lower=1) - 1).min()
        exposure_check = {"scaled_control_return": float(scaled.iloc[-1] - 1), "scaled_control_max_drawdown": float(drawdown),
                          "exposure_ratio": exposure_ratio, "diagnostic_only": True}
    summary = {
        "reference": reference["metrics"], "inputs": inputs,
        "mapping": {"source": "带日期的社区旧版成分表及9月官方调仓", "sessions": len(date_keys),
                    "coverage": sum(covered) / sum(total), "min_daily": min(c / t for c, t in zip(covered, total)),
                    "missing_examples": missing.most_common(15), "snapshots": len(snapshots)},
        "arms": {label: {"metrics": result["metrics"], "annual": annual_returns(result),
                          "signal_funnel": result["signal_funnel"],
                          "result_sha256": sha256(args.out_dir / f"{label}.json")} for label, result in runs.items()},
        "exposure_diagnostic": exposure_check,
        "total_return_difference": b["total_return"] - a["total_return"],
    }
    if not math.isclose(sum(covered) + sum(missing.values()), sum(total)):
        raise ValueError("板块覆盖统计不闭合")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"验收摘要: {args.out_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
