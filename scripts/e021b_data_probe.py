#!/usr/bin/env python
"""探测现有 Alpaca 权限对 E021B「历史股票池与样本」所需数据的覆盖边界（只读）。

用途（不采购、不下单、不改动任何研究结果）：
1. 确认 ``/v2/assets`` 能否返回已退市标的（status=inactive）及其字段；
2. 用已知退市标的验证 SIP+split 历史日线是否可取（区分「数据缺失」与「无权限」）；
3. 用活跃标的做对照，并记录账户对非主要标的的覆盖情况；
4. 把每次请求的结果、耗时与错误脱敏后写入 JSON 报告。

凭据只从环境变量读取（可用 ``--env-file .env`` 从本机 .env 载入，仍不打印）：
    FREQTRADE__EXCHANGE__KEY
    FREQTRADE__EXCHANGE__SECRET

退出码：0 探测完成（无论单项成功/失败，结果见报告）；2 缺少凭据或报告写入失败。
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

KEY_ENV = "FREQTRADE__EXCHANGE__KEY"
SECRET_ENV = "FREQTRADE__EXCHANGE__SECRET"
PAPER_BASE = "https://paper-api.alpaca.markets"

# 已知退市标的（进入今日研究窗口前后的样本，用于验证退市数据是否可取）：
# TWTR 2022-10-27 被收购退市；FRC 2023-05-01 被接管退市；SIVB 2023-03-10 停牌后退市；
# WBA 2025-08-28 被收购退市；JNPR 2025-07-02 被收购退市。
DELISTED_PROBES = [
    ("TWTR", "2022-06-01", "2022-07-15"),
    ("FRC", "2023-03-01", "2023-05-02"),
    ("SIVB", "2023-03-01", "2023-03-20"),
    ("WBA", "2025-06-01", "2025-09-15"),
    ("JNPR", "2025-04-01", "2025-08-15"),
]
CONTROL_ACTIVE = [
    ("AAPL", "2024-01-02", "2024-01-31"),
    ("CAVA", "2023-06-01", "2023-06-30"),
]

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def utc(day: str) -> dt.datetime:
    return dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc)


def load_env_file(path: Path) -> list[str]:
    """把 .env 中缺失的变量装入 os.environ，返回已载入的变量名（不含值）。"""
    loaded: list[str] = []
    if not path.is_file():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, _, value = line.partition("=")
        name = name.strip()
        if not name or name in os.environ:
            continue
        os.environ[name] = value.strip().strip('"').strip("'")
        loaded.append(name)
    return loaded


def mask(text: str, secrets: list[str]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text.replace("\n", " ")[:400]


def jsonable(value):
    if hasattr(value, "value"):
        return value.value
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return str(value)


def describe_asset(asset) -> dict:
    fields = {}
    for name in (
        "id",
        "class",
        "exchange",
        "symbol",
        "name",
        "status",
        "tradable",
        "marginable",
        "shortable",
        "easy_to_borrow",
        "fractionable",
        "attributes",
    ):
        value = getattr(asset, name, None)
        fields[name] = jsonable(value)
    return fields


def bars_summary(bars) -> dict:
    if not bars:
        return {"count": 0}
    first, last = bars[0], bars[-1]
    return {
        "count": len(bars),
        "first": first.timestamp.isoformat(),
        "first_close": float(first.close),
        "last": last.timestamp.isoformat(),
        "last_close": float(last.close),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="reports/32-e021b-alpaca-probe.json")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()

    loaded = load_env_file(Path(args.env_file))
    key = os.environ.get(KEY_ENV, "")
    secret = os.environ.get(SECRET_ENV, "")
    secrets = [key, secret]
    if not key or not secret:
        print(f"missing credentials: {KEY_ENV} / {SECRET_ENV} (env-file loaded: {loaded})", file=sys.stderr)
        return 2

    report: dict = {
        "generated_at": dt.datetime.now(dt.timezone.utc).astimezone().isoformat(timespec="seconds"),
        "purpose": "E021B data coverage probe (read-only)",
        "credentials": {"source": "environment" if not loaded else f"environment + {args.env_file}", "key_env": KEY_ENV},
        "assets": {"targeted": [], "inactive_listing": {}},
        "bars": [],
        "summary": {},
    }

    from alpaca.common.exceptions import APIError
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame
    from alpaca.trading.client import TradingClient

    trading = TradingClient(key, secret, paper=True)
    data_client = StockHistoricalDataClient(key, secret)

    # 1) 定向查询资产：退市标的是否仍可解析、字段是否含退市日期
    probe_symbols = [symbol for symbol, _, _ in DELISTED_PROBES] + ["AAPL"]
    for symbol in probe_symbols:
        started = time.monotonic()
        try:
            asset = trading.get_asset(symbol)
            record = describe_asset(asset)
        except APIError as exc:
            record = {"symbol": symbol, "error": mask(f"{type(exc).__name__}: {exc}", secrets)}
        except Exception as exc:  # noqa: BLE001 - 探测脚本需记录任何失败
            record = {"symbol": symbol, "error": mask(f"{type(exc).__name__}: {exc}", secrets)}
        record["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
        report["assets"]["targeted"].append(record)

    # 2) 批量列举 inactive 资产，检查是否可枚举以及字段里是否含退市日期
    try:
        import requests

        started = time.monotonic()
        response = requests.get(
            f"{PAPER_BASE}/v2/assets",
            params={"status": "inactive", "asset_class": "us_equity"},
            headers={"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret},
            timeout=60,
        )
        elapsed = round((time.monotonic() - started) * 1000, 1)
        listing: dict = {"status_code": response.status_code, "elapsed_ms": elapsed}
        if response.ok:
            payload = response.json()
            listing["count"] = len(payload)
            if payload:
                sample = payload[0]
                listing["fields"] = sorted(sample.keys())
                listing["sample"] = {k: sample.get(k) for k in ("symbol", "name", "exchange", "status", "class")}
                listing["has_delisting_date_field"] = any(
                    "delist" in field.lower() or field.lower().endswith("_date") for field in sample
                )
        else:
            listing["body"] = mask(response.text, secrets)
        report["assets"]["inactive_listing"] = listing
    except Exception as exc:  # noqa: BLE001
        report["assets"]["inactive_listing"] = {"error": mask(f"{type(exc).__name__}: {exc}", secrets)}

    # 3) 退市标的 SIP+split 日线；活跃标的做对照
    for symbol, start, end in DELISTED_PROBES + CONTROL_ACTIVE:
        started = time.monotonic()
        record = {"symbol": symbol, "window": [start, end], "feed": "sip", "adjustment": "split"}
        try:
            request = StockBarsRequest(
                symbol_or_symbols=symbol,
                timeframe=TimeFrame.Day,
                start=utc(start),
                end=utc(end),
                adjustment=Adjustment.SPLIT,
                feed=DataFeed.SIP,
            )
            bar_set = data_client.get_stock_bars(request)
            bars = bar_set.data.get(symbol, [])
            record.update(bars_summary(bars))
            record["group"] = "delisted" if (symbol, start, end) in DELISTED_PROBES else "active_control"
        except Exception as exc:  # noqa: BLE001
            record["error"] = mask(f"{type(exc).__name__}: {exc}", secrets)
            record["group"] = "delisted" if (symbol, start, end) in DELISTED_PROBES else "active_control"
        record["elapsed_ms"] = round((time.monotonic() - started) * 1000, 1)
        report["bars"].append(record)

    delisted_bars = [item for item in report["bars"] if item.get("group") == "delisted"]
    active_bars = [item for item in report["bars"] if item.get("group") == "active_control"]
    report["summary"] = {
        "inactive_assets_resolvable": sum(
            1
            for item in report["assets"]["targeted"]
            if item.get("status") == "inactive" and not item.get("error")
        ),
        "inactive_listing_count": report["assets"]["inactive_listing"].get("count"),
        "inactive_listing_has_delisting_date_field": report["assets"]["inactive_listing"].get(
            "has_delisting_date_field"
        ),
        "delisted_bar_probes": len(delisted_bars),
        "delisted_bar_probes_with_data": sum(1 for item in delisted_bars if item.get("count", 0) > 0),
        "active_control_probes": len(active_bars),
        "active_control_with_data": sum(1 for item in active_bars if item.get("count", 0) > 0),
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    for item in report["assets"]["targeted"]:
        print(f"asset {item.get('symbol')}: status={item.get('status')} name={item.get('name')} error={item.get('error')}")
    for item in report["bars"]:
        print(
            f"bars {item['symbol']} [{item['group']}]: count={item.get('count')} "
            f"first={item.get('first')} last={item.get('last')} error={item.get('error')}"
        )
    print(f"report: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
