"""E021B-1：成员表/行情验收统计与固定参数首轮结果摘要。

输入：
    user_data/data/sp500_membership/membership_by_session.feather
    user_data/data/sp500_membership/membership_manifest.json
    user_data/data/sp500_sip_split/manifest.json
    user_data/backtest_results/e021b_1/*.json（strategy_engine 输出）
输出：
    reports/34-e021b-1-summary.json（可入 Git 的小体积摘要）

统计内容：数据覆盖、成员表与已知退市事件交叉核对、各策略逐年交易/收益、退出原因、
标的集中度、拒单漏斗、退市事件，以及 10 只原型名单的回归对照。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

# 2024-01 至 2026-09 期间已知的 S&P 500 被收购退市样本（用于交叉核对成员表与行情截止）。
KNOWN_DELISTINGS = {
    "HES": "2025-07-18 Chevron 收购完成",
    "ANSS": "2025-07-17 Synopsys 收购完成",
    "JNPR": "2025-07-02 HPE 收购完成",
    "WBA": "2025-08-28 Sycamore 收购完成",
}


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_run(result: dict, inputs: dict, sessions: list[str], closes: dict, members: dict) -> None:
    def require(check: bool, description: str) -> None:
        if not check:
            raise SystemExit(f"{result['strategy']} 验收失败: {description}")

    require(result.get("inputs") == inputs, "结果与当前输入指纹不符")
    require([row["session"] for row in result["daily"]] == sessions, "日账本缺交易日或顺序不一致")
    funnel, orders = result["funnel"], result["orders"]
    candidates = Counter((r["session"], r["symbol"]) for r in funnel["candidate_details"])
    buys = [r for r in orders if r["side"] == "buy"]
    classified = Counter((r["session"], r["symbol"]) for r in [*buys, *funnel["rejections"]])
    require(candidates == classified and sum(candidates.values()) == funnel["candidates"]
            and max(candidates.values(), default=1) == 1 and len(buys) == funnel["buys"], "候选未唯一归类")
    for reason in ("gap", "stop_distance", "capacity", "cash"):
        require(funnel[f"rejected_{reason}"] == sum(r["reason"] == reason for r in funnel["rejections"]),
                f"候选计数与明细不同: {reason}")

    cash = result["metrics"]["initial_cash"]
    positions: dict[str, int] = {}
    orders_by_date: dict[str, list] = defaultdict(list)
    actions_by_date: dict[str, list] = defaultdict(list)
    settle_count = 0
    for row in orders:
        orders_by_date[row["session"]].append(row)
    for row in funnel["delistings"]:
        actions_by_date[row["session"]].append(row)
    require(set(orders_by_date) | set(actions_by_date) <= set(sessions), "出现计分窗口外事件")

    from bisect import bisect_right

    previous = dict(zip(sessions, sorted(members)))
    for row in result["daily"]:
        date = row["session"]
        for event in actions_by_date[date]:
            if event["status"] == "receivable_opened":
                require(positions.pop(event["symbol"], None) == event["shares"], f"{date} 应收股数不符")
            elif event["status"] == "cash_settled":
                cash += event["proceeds"]
                settle_count += 1
            else:
                require(False, f"{date} 未识别的公司行动")
        for order in orders_by_date[date]:
            value = order["price"] * order["shares"]
            symbol = order["symbol"]
            if order["side"] == "buy":
                require(symbol not in positions, f"{date} 重复开仓 {symbol}")
                require(symbol in members[date] and symbol in members[previous[date]], f"{date} 非成员买入 {symbol}")
                positions[symbol] = order["shares"]
                cash -= value + order["fee"]
            else:
                require(order["side"] == "sell" and positions.pop(symbol, None) == order["shares"], f"{date} 卖出无持仓")
                cash += value - order["fee"]
        stock = 0.0
        for symbol, shares in positions.items():
            dates, prices = closes[symbol]
            i = bisect_right(dates, date) - 1
            require(i >= 0, f"{date} {symbol} 缺估值")
            stock += shares * prices[i]
        claims = sum(item["value"] for item in row.get("receivables", {}).values())
        require(positions == row["positions"] and cash >= -1e-7
                and math.isclose(cash, row["cash"], rel_tol=0, abs_tol=1e-6)
                and math.isclose(stock, row["stock"], rel_tol=0, abs_tol=1e-6)
                and math.isclose(cash + stock + claims, row["nav"], rel_tol=0, abs_tol=1e-6),
                f"{date} 账本不闭合")
    require(result["metrics"]["trades"] == len(orders) - len(buys) + settle_count
            and result["metrics"]["final_value"] == result["daily"][-1]["nav"], "终值或平仓统计不符")


def run_stats(path: Path) -> dict:
    result = load_json(path)
    orders = result["orders"]
    daily = pd.DataFrame(result["daily"])
    daily["session"] = pd.to_datetime(daily["session"])
    daily = daily.set_index("session")
    nav = daily["nav"]
    yearly: dict[str, dict] = {}
    start_nav = result["metrics"]["initial_cash"]
    buys = [order for order in orders if order["side"] == "buy"]
    sells = [order for order in orders if order["side"] == "sell"]
    closes = [*sells, *(r for r in result["funnel"].get("delistings", []) if "realized" in r)]
    for year, group in nav.groupby(nav.index.year):
        end_nav = group.iloc[-1]
        yearly[str(year)] = {
            "sessions": int(len(group)),
            "start_nav": round(float(start_nav), 2),
            "end_nav": round(float(end_nav), 2),
            "return": float(end_nav / start_nav - 1),
            "closed_trades": sum(r["session"][:4] == str(year) for r in closes),
            "mean_exposure": float((daily.loc[group.index, "stock"] / group).mean()),
            "min_nav": round(float(group.min()), 2),
            "max_nav": round(float(group.max()), 2),
        }
        start_nav = end_nav
    exits = result["funnel"]["exits"]
    realized = [order["realized"] for order in closes]
    wins = [value for value in realized if value > 0]
    profits = [value for value in realized if value > 0]
    losses = [value for value in realized if value <= 0]
    by_symbol: dict[str, float] = {}
    for order in closes:
        by_symbol[order["symbol"]] = by_symbol.get(order["symbol"], 0.0) + order["realized"]
    ordered_symbols = sorted(by_symbol.items(), key=lambda item: item[1], reverse=True)
    positives = [value for _, value in ordered_symbols if value > 0]
    top5_share = (
        round(sum(value for _, value in ordered_symbols[:5] if value > 0) / sum(positives), 4)
        if positives
        else None
    )
    funnel = result["funnel"]
    return {
        "file": str(path),
        "metrics": result["metrics"],
        "universe": result["universe"],
        "yearly": yearly,
        "trade_stats": {
            "entries": len(buys),
            "exits": len(closes),
            "win_rate": round(len(wins) / len(realized), 4) if realized else None,
            "avg_win": round(float(sum(wins) / len(wins)), 2) if wins else None,
            "avg_loss": round(float(sum(losses) / len(losses)), 2) if losses else None,
            "payoff_ratio": round((sum(profits) / len(profits)) / abs(sum(losses) / len(losses)), 3)
            if profits and losses
            else None,
            "top5_symbol_positive_share": top5_share,
            "symbols_traded": len(by_symbol),
            "orders_on_ticker_change_symbols": {
                symbol: sum(1 for order in orders if order["symbol"] == symbol)
                for symbol in ("CDAY", "DAY", "PARA", "PSKY")
            },
            "top_symbols": [{"symbol": symbol, "realized": round(value, 2)} for symbol, value in ordered_symbols[:8]],
            "worst_symbols": [{"symbol": symbol, "realized": round(value, 2)} for symbol, value in ordered_symbols[-5:]],
        },
        "exit_reasons": exits,
        "funnel": {
            "candidates": funnel["candidates"],
            "rejected_not_member": funnel.get("rejected_not_member", 0),
            "rejected_gap": funnel["rejected_gap"],
            "rejected_stop_distance": funnel["rejected_stop_distance"],
            "rejected_capacity": funnel["rejected_capacity"],
            "rejected_cash": funnel["rejected_cash"],
            "buys": funnel["buys"],
        },
        "delistings": funnel.get("delistings", []),
        "final_positions": result["final_positions"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--membership", default="user_data/data/sp500_membership/membership_by_session.feather")
    parser.add_argument("--membership-manifest", default="user_data/data/sp500_membership/membership_manifest.json")
    parser.add_argument("--data-dir", default="user_data/data/sp500_sip_split")
    parser.add_argument("--data-manifest", default="user_data/data/sp500_sip_split/manifest.json")
    parser.add_argument("--supplemental-manifest", help="与原清洗清单并用的补充行情哈希")
    parser.add_argument("--corporate-actions", help="与三套结果一致的公司行动文件")
    parser.add_argument("--runs", nargs="+", default=[
        "user_data/backtest_results/e021b_1/str02_sp500_pit.json",
        "user_data/backtest_results/e021b_1/str01_sp500_pit.json",
        "user_data/backtest_results/e021b_1/base03_sp500_pit.json",
    ])
    parser.add_argument("--regression", default="user_data/backtest_results/e021b_1/regress_str02_10names.json")
    parser.add_argument("--out-json", required=True, help="写入新验收结果，禁止覆盖旧报告")
    args = parser.parse_args()

    from strategy_engine import input_fingerprints

    run_paths = [REPO_ROOT / path for path in args.runs]
    reg_path = REPO_ROOT / args.regression
    out_path = REPO_ROOT / args.out_json
    missing_files = [str(path) for path in [*run_paths, reg_path] if not path.is_file()]
    if missing_files:
        raise SystemExit(f"缺少必需回测结果: {missing_files}")
    if len(run_paths) != 3 or {load_json(path)["strategy"] for path in run_paths} != {"STR-01", "STR-02", "BASE-03"}:
        raise SystemExit("须提供 STR-01、STR-02、BASE-03 各一套结果")
    if out_path.exists():
        raise SystemExit(f"拒绝覆盖验收报告: {out_path}")
    membership_manifest = load_json(REPO_ROOT / args.membership_manifest)
    data_manifest = load_json(REPO_ROOT / args.data_manifest)
    data_dir = REPO_ROOT / args.data_dir
    cleaning = load_json(data_dir / "cleaning_manifest.json")
    expected_price_hashes = {r["symbol"]: r["sha256_after"] for r in cleaning["items"]}
    if args.supplemental_manifest:
        supplements = load_json(REPO_ROOT / args.supplemental_manifest)
        if (supplements["feed"], supplements["adjustment"]) != (data_manifest["feed"], data_manifest["adjustment"]):
            raise SystemExit("补充行情口径与原快照不同")
        expected_price_hashes.update({r["symbol"]: r["sha256"] for r in supplements["requests"] if r["status"] == "ok"})
    excluded = dict(membership_manifest.get("run_universe", {}).get("excluded") or {})
    excluded_symbols = set(excluded)
    membership_path = REPO_ROOT / args.membership
    symbols_path = membership_path.with_name("symbols_run.txt")
    symbols = symbols_path.read_text(encoding="utf-8").splitlines()
    window = membership_manifest["window"]
    if (sha256_file(membership_path) != membership_manifest["membership"]["output_sha256"]
            or sha256_file(symbols_path) != membership_manifest["run_universe"]["file_sha256"]):
        raise SystemExit("成员快照或运行名单与指纹不符")
    inputs = input_fingerprints(data_dir, symbols, membership_path,
                                REPO_ROOT / args.corporate_actions if args.corporate_actions else None)
    if any(expected_price_hashes.get(symbol) != digest for symbol, digest in inputs["price_sha256"].items()):
        raise SystemExit("行情文件与清洗或补充清单不符")
    membership = pd.read_feather(membership_path)
    membership["session"] = pd.to_datetime(membership["session"]).dt.normalize()
    if membership.duplicated(["session", "symbol"]).any() or membership[["session", "symbol"]].isna().any().any():
        raise SystemExit("成员快照有空值或重复")
    if (set(membership["symbol"]) - excluded_symbols) - set(symbols):
        raise SystemExit("运行名单缺未排除的当期成员")
    membership_all = membership.copy()
    membership = membership.loc[(membership["session"] >= window["start"]) & (membership["session"] < window["end_exclusive"])]
    member_pairs = set(zip(membership["session"], membership["symbol"]))
    run_member_pairs = {(session, symbol) for session, symbol in member_pairs if symbol not in excluded_symbols}

    # --- 数据覆盖 ---
    last_bar: dict[str, pd.Timestamp] = {}
    first_bar: dict[str, pd.Timestamp] = {}
    rows_by_symbol: dict[str, int] = {}
    session_sets: dict[str, set[pd.Timestamp]] = {}
    closes: dict[str, tuple[list, list]] = {}
    member_row_anomalies: list[dict] = []
    for path in sorted(data_dir.glob("*-1d.feather")):
        frame = pd.read_feather(path)
        frame["session"] = pd.to_datetime(frame["date"], utc=True).dt.tz_convert("America/New_York").dt.normalize().dt.tz_localize(None)
        symbol = path.name[: -len("-1d.feather")].replace("_", "/")
        if frame["session"].duplicated().any() or not frame["session"].is_monotonic_increasing:
            raise SystemExit(f"行情交易日重复或乱序: {symbol}")
        session_sets[symbol] = set(frame["session"])
        closes[symbol] = (frame["session"].dt.strftime("%Y-%m-%d").tolist(), frame["close"].tolist())
        last_bar[symbol] = frame["session"].max()
        first_bar[symbol] = frame["session"].min()
        rows_by_symbol[symbol] = int(len(frame))
        scored = frame[frame["session"] >= pd.Timestamp(window["start"])]
        zero_member = sum(1 for session in scored.loc[scored["volume"] == 0, "session"] if (session, symbol) in member_pairs)
        big_member = sum(1 for session in scored.loc[scored["close"] > 10000, "session"] if (session, symbol) in member_pairs)
        if zero_member or big_member:
            member_row_anomalies.append(
                {
                    "symbol": symbol,
                    "in_window_member_zero_volume_sessions": zero_member,
                    "in_window_member_price_above_10000_sessions": big_member,
                    "window_median_close": round(float(scored["close"].median()), 4),
                }
            )

    sessions_sorted = sorted(membership["session"].unique())
    from e021b_1_membership import nyse_sessions

    start, end = pd.Timestamp(window["start"]), pd.Timestamp(window["end_exclusive"])
    expected_dates = nyse_sessions(str(start.date()), str((end - pd.Timedelta(days=1)).date()))
    prior = nyse_sessions(str((start - pd.Timedelta(days=14)).date()), str((start - pd.Timedelta(days=1)).date()))[-1]
    if sessions_sorted != expected_dates or prior not in set(membership_all["session"]):
        raise SystemExit("成员快照不覆盖完整计分日及前一交易日")
    missing_run = [(str(date.date()), symbol) for date, symbol in sorted(run_member_pairs)
                   if date not in session_sets.get(symbol, set())]
    if not run_member_pairs or len(missing_run) / len(run_member_pairs) >= 0.001:
        raise SystemExit("运行成员行情缺失率不满足 <0.1% 门槛")
    for date, symbol in missing_run:
        if symbol not in last_bar or not pd.Timestamp(date) > last_bar[symbol]:
            raise SystemExit(f"运行成员出现未说明的内部行情缺失: {date} {symbol}")
    member_sets = {
        session: set(group["symbol"]) for session, group in membership.groupby("session")
    }
    coverage: list[float] = []
    coverage_run: list[float] = []
    missing_pairs = 0
    missing_by_session: dict[str, int] = {}
    for session in sessions_sorted:
        members = member_sets[pd.Timestamp(session)]
        available = sum(1 for symbol in members if session in session_sets.get(symbol, set()))
        coverage.append(available / len(members) if members else 0.0)
        members_run = members - excluded_symbols
        available_run = sum(1 for symbol in members_run if session in session_sets.get(symbol, set()))
        coverage_run.append(available_run / len(members_run) if members_run else 0.0)
        gap = len(members) - available
        missing_pairs += gap
        if gap:
            missing_by_session[str(pd.Timestamp(session).date())] = gap

    # --- 成员表与已知退市事件交叉核对 ---
    cross_checks: dict[str, dict] = {}
    for symbol, note in KNOWN_DELISTINGS.items():
        in_membership = membership[membership["symbol"] == symbol]["session"]
        cross_checks[symbol] = {
            "note": note,
            "membership_last_session": str(pd.Timestamp(in_membership.max()).date()) if len(in_membership) else None,
            "price_last_session": str(last_bar[symbol].date()) if symbol in last_bar else None,
            "price_rows": rows_by_symbol.get(symbol),
        }

    trims = sorted(
        (
            {"symbol": symbol, "rows": rows_by_symbol[symbol], "first": str(first_bar[symbol].date()), "last": str(last_bar[symbol].date())}
            for symbol in last_bar
            if last_bar[symbol] < pd.Timestamp("2026-09-30")
        ),
        key=lambda item: item["last"],
    )
    late_listed = sorted(
        (
            {"symbol": symbol, "first": str(first_bar[symbol].date()), "rows": rows_by_symbol[symbol]}
            for symbol in first_bar
            if first_bar[symbol] > pd.Timestamp("2022-01-31")
        ),
        key=lambda item: item["first"],
    )

    runs = {}
    member_lookup = {date.strftime("%Y-%m-%d"): set(rows["symbol"])
                     for date, rows in membership_all.loc[(membership_all["session"] >= prior) & (membership_all["session"] < end)].groupby("session")}
    session_keys = [str(date.date()) for date in expected_dates]
    for path in run_paths:
        result = load_json(path)
        if result["start"] != window["start"] or result["end"] != window["end_exclusive"]:
            raise SystemExit(f"回测区间与成员清单不符: {path}")
        validate_run(result, inputs, session_keys, closes, member_lookup)
        stats = run_stats(path)
        stats["strategy"] = result["strategy"]
        runs[result["strategy"]] = stats

    regression = {}
    reg = load_json(reg_path)
    regression = {
            "file": str(reg_path),
            "sha256": sha256_file(reg_path),
            "metrics": reg["metrics"],
            "orders": len(reg["orders"]),
            "frozen_expectation": {"final_value": 99396.31586355052, "trades": 17},
            "matches_frozen": {
                "final_value": abs(reg["metrics"]["final_value"] - 99396.31586355052) < 1e-6,
                "trades": reg["metrics"]["trades"] == 17,
            },
    }
    if not all(regression["matches_frozen"].values()) or regression["orders"] != 34:
        raise SystemExit("十股回归未达到冻结基线")

    result_files = {}
    for run_path in args.runs:
        path = REPO_ROOT / run_path
        if path.is_file():
            result_files[run_path] = {"sha256": sha256_file(path), "size_bytes": path.stat().st_size}
    if reg_path.is_file():
        result_files[str(reg_path)] = {"sha256": sha256_file(reg_path), "size_bytes": reg_path.stat().st_size}

    summary = {
        "experiment": "E021B-1",
        "verification": {"input_fingerprints": inputs, "order_and_daily_ledgers_verified": True,
                         "funnel_verified": True},
        "generated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "source": {
            "membership": membership_manifest["source"],
            "membership_outputs": {
                "sessions": membership_manifest["membership"]["sessions"],
                "members_min": membership_manifest["membership"]["members_min"],
                "members_max": membership_manifest["membership"]["members_max"],
                "rows": membership_manifest["membership"]["rows"],
                "output_sha256": membership_manifest["membership"]["output_sha256"],
            },
            "download_universe": membership_manifest["download_universe"],
            "run_universe": membership_manifest.get("run_universe", {}),
            "price_data": {
                "feed": data_manifest["feed"],
                "adjustment": data_manifest["adjustment"],
                "window": data_manifest["window"],
                "baseline_symbols_requested": data_manifest["symbols_requested"],
                "ok": data_manifest["ok"],
                "supplemental_loaded": len(set(symbols) - {r["symbol"] for r in cleaning["items"]}),
                "unavailable": data_manifest["unavailable"],
                "errors": data_manifest["errors"],
            },
        },
        "data_acceptance": {
            "symbols_with_files": len(last_bar),
            "symbols_trimmed_before_window_end": len(trims),
            "symbols_listed_after_2022_01": len(late_listed),
            "trimmed_samples": trims[:12],
            "late_listed_samples": late_listed[-8:],
            "membership_session_coverage": {
                "sessions": len(coverage),
                "min": round(min(coverage), 6),
                "mean": round(float(pd.Series(coverage).mean()), 6),
                "sessions_below_one": sum(1 for value in coverage if value < 1.0),
                "missing_member_sessions_total": missing_pairs,
                "worst_sessions": sorted(missing_by_session.items(), key=lambda item: item[1], reverse=True)[:8],
            },
            "membership_session_coverage_run_universe": {
                "sessions": len(coverage_run),
                "min": round(min(coverage_run), 6),
                "mean": round(float(pd.Series(coverage_run).mean()), 6),
                "sessions_below_one": sum(1 for value in coverage_run if value < 1.0),
                "missing_member_sessions_total": len(missing_run),
                "missing_member_sessions": [{"session": date, "symbol": symbol, "reason": "after_last"}
                                            for date, symbol in missing_run],
            },
            "known_delisting_cross_checks": cross_checks,
        },
        "data_quality": {
            "run_universe_exclusions": excluded,
            "cleaning": (
                {
                    "rule": cleaning["rule"],
                    "files_changed": cleaning["files_changed"],
                    "rows_before": cleaning["rows_before"],
                    "rows_after": cleaning["rows_after"],
                    "changed_symbols": [
                        {
                            "symbol": item["symbol"],
                            "rows_dropped": item["rows_dropped"],
                            "dropped_range": item.get("dropped_range"),
                        }
                        for item in cleaning["items"]
                        if item["rows_dropped"]
                    ],
                }
                if cleaning
                else None
            ),
            "member_row_anomalies": member_row_anomalies,
            "notes": [
                "行情清洗规则 v1：删除 volume<=0 的占位/无成交行（7 个文件共 2,076 行）。"
                "典型问题：FI 在 2023-06-07 之前是 3.15 美元常数占位、成交量为 0，随后拼接真实行情，"
                "造成 +3575% 假跳空并让 FI 提前满足 252 日 eligibility；清洗后 FI 从 2023-06-07 起算。"
                "独立复核确认该污染曾让 FI 在 2024-02-16/2024-04-09 进入候选（未成交），清洗后不再出现。",
                "PARA 的 Alpaca split-adjusted 序列量纲异常（split 调整把价格 ×10000、成交量 ÷10000；raw 序列与该公司行动因子一致），"
                "窗口内 24 个成员 session 零成交量；已从运行池排除，实测三策略在其上均无成交。",
                "INFO/SBNY/SATS/ATVI/BIIB 的零成交量行已由清洗规则删除，且这些行不与成员期重叠，不影响本轮。"
                "NVR 的高股价（约 7,500 美元）属实。",
                "CDAY→DAY（2024-02-01）为代码变更，身份映射仍需单独核验；旧代码缺行情本身不会生成卖单。",
                "PARA→PSKY（2025-08-08）为代码变更/合并：PARA 已排除；PSKY 自 2025-08-08 起作为成员参与。",
                "MRNA 2026-08-19 单日 +177%（成交量 1.99 亿股）为极端异动，原因未核实；本轮无成交。",
            ],
        },
        "runs": runs,
        "result_files": result_files,
        "regression_10_names": regression,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")

    print(json.dumps({
        "price_ok": summary["source"]["price_data"]["ok"],
        "symbols_with_files": len(last_bar),
        "trimmed_before_end": len(trims),
        "coverage_min": summary["data_acceptance"]["membership_session_coverage"]["min"],
        "coverage_mean": summary["data_acceptance"]["membership_session_coverage"]["mean"],
        "coverage_run_min": summary["data_acceptance"]["membership_session_coverage_run_universe"]["min"],
        "coverage_run_mean": summary["data_acceptance"]["membership_session_coverage_run_universe"]["mean"],
        "sessions_below_one": summary["data_acceptance"]["membership_session_coverage"]["sessions_below_one"],
        "member_row_anomalies": member_row_anomalies,
        "cross_checks": cross_checks,
        "runs": {
            name: {
                "trades": run["metrics"]["trades"],
                "total_return": run["metrics"]["total_return"],
                "exposure": run["metrics"]["avg_market_exposure"],
                "drawdown": run["metrics"]["max_drawdown"],
                "funnel": run["funnel"],
                "exit_reasons": run["exit_reasons"],
                "delistings": run["delistings"],
                "ticker_change_orders": run["trade_stats"].get("orders_on_ticker_change_symbols"),
            }
            for name, run in runs.items()
        },
        "regression": regression,
    }, ensure_ascii=False, indent=2))
    print(f"summary: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
