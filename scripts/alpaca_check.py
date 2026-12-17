#!/usr/bin/env python
"""验证 Alpaca paper 凭据与行情访问权限，输出脱敏报告。

用法（Git Bash）：
    set -a; source .env; set +a
    ./.venv/Scripts/python.exe scripts/alpaca_check.py

凭据只从环境变量读取，不写入报告、不打印完整值：
    FREQTRADE__EXCHANGE__KEY
    FREQTRADE__EXCHANGE__SECRET

退出码：0 通过；1 鉴权或必需行情检查失败；2 缺少环境变量。
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from pathlib import Path

REPORT_DEFAULT = Path("reports/08-alpaca-permissions.md")
KEY_ENV = "FREQTRADE__EXCHANGE__KEY"
SECRET_ENV = "FREQTRADE__EXCHANGE__SECRET"

# Windows 控制台默认 GBK，统一成 UTF-8 避免中文乱码
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def utc(year: int, month: int, day: int) -> dt.datetime:
    return dt.datetime(year, month, day, tzinfo=dt.timezone.utc)


def mask(value: str) -> str:
    """只保留末 4 位，避免报告泄露凭据。"""
    if not value:
        return "（空）"
    return f"****{value[-4:]}（长度 {len(value)}）"


def describe_error(exc: Exception, secrets: list[str]) -> str:
    """把异常转成脱敏的一行说明。"""
    text = f"{type(exc).__name__}: {exc}"
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text.replace("\n", " ")[:300]


def get_bars(client, symbol: str, start: dt.datetime, end: dt.datetime,
             feed, adjustment, limit: int | None = None):
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame

    request = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Day,
        start=start,
        end=end,
        adjustment=adjustment,
        feed=feed,
        limit=limit,
    )
    return client.get_stock_bars(request).data.get(symbol, [])


def summarize_bars(bars) -> str:
    """描述返回的日线数量和首末原始时间戳。"""
    if not bars:
        return "0 根"
    first, last = bars[0], bars[-1]
    return (
        f"{len(bars)} 根；首 {first.timestamp.isoformat()} "
        f"收 {first.close}；末 {last.timestamp.isoformat()} 收 {last.close}"
    )


def main() -> int:
    from alpaca.common.exceptions import APIError
    from alpaca.data.enums import Adjustment, DataFeed
    from alpaca.data.historical.stock import StockHistoricalDataClient
    from alpaca.data.requests import StockLatestBarRequest
    from alpaca.trading.client import TradingClient

    api_key = os.environ.get(KEY_ENV, "").strip()
    api_secret = os.environ.get(SECRET_ENV, "").strip()
    if not api_key or not api_secret:
        print(
            f"缺少环境变量 {KEY_ENV} / {SECRET_ENV}。\n"
            "先在 .env 中填写，再执行：set -a; source .env; set +a",
            file=sys.stderr,
        )
        return 2

    secrets = [api_key, api_secret]
    results: list[tuple[str, str, str]] = []  # (检查项, 结果, 说明)
    now_utc = dt.datetime.now(dt.timezone.utc)

    # 1. 账户鉴权（强制 paper 端点）
    trading = TradingClient(api_key, api_secret, paper=True)
    try:
        account = trading.get_account()
    except APIError as exc:
        print(f"鉴权失败：{describe_error(exc, secrets)}", file=sys.stderr)
        return 1

    account_state = "通过" if account.status == "ACTIVE" else "异常"
    results.append((
        "账户鉴权（paper-api）",
        account_state,
        f"状态 {account.status}，币种 {account.currency}，"
        f"现金 {account.cash}，购买力 {account.buying_power}，"
        f"账户号尾号 {account.account_number[-4:]}",
    ))
    if account.account_blocked or account.trading_blocked:
        results.append(("账户可用性", "异常", "账户或交易被限制，需在 Alpaca 后台检查"))

    # 2. 交易时钟
    try:
        clock = trading.get_clock()
        results.append((
            "交易时钟",
            "通过",
            f"当前 {'开市' if clock.is_open else '休市'}，"
            f"下次开盘 {clock.next_open.isoformat()}",
        ))
    except APIError as exc:
        results.append(("交易时钟", "失败", describe_error(exc, secrets)))

    # 3. IEX + split 日线：早/中/近期三个窗口
    data_client = StockHistoricalDataClient(api_key, api_secret)
    iex_windows = [
        ("SPY", utc(2022, 1, 3), utc(2022, 1, 8), "2022 年初（预热起点）"),
        ("SPY", utc(2024, 1, 2), utc(2024, 1, 6), "2024-01（计分起点）"),
        ("SPY", utc(2026, 9, 28), utc(2026, 10, 1), "2026-09（计分末端）"),
        ("NVDA", utc(2024, 6, 7), utc(2024, 6, 12), "NVDA 拆股 2024-06-10 前后"),
    ]
    iex_ok = True
    for symbol, start, end, label in iex_windows:
        try:
            bars = get_bars(data_client, symbol, start, end,
                            DataFeed.IEX, Adjustment.SPLIT, limit=10)
            state = "通过" if bars else "无数据"
            iex_ok = iex_ok and bool(bars)
            results.append((f"IEX/split 日线 {symbol} {label}", state, summarize_bars(bars)))
        except APIError as exc:
            iex_ok = False
            results.append((f"IEX/split 日线 {symbol} {label}", "失败",
                            describe_error(exc, secrets)))

    # 4. 最近一根 IEX 日线
    try:
        latest_map = data_client.get_stock_latest_bar(
            StockLatestBarRequest(symbol_or_symbols="SPY", feed=DataFeed.IEX)
        )
        latest = latest_map.get("SPY")  # 本版本返回 dict[symbol, Bar]
        if latest is None:
            results.append(("IEX 最新日线 SPY", "无数据", "返回为空"))
        else:
            results.append((
                "IEX 最新日线 SPY",
                "通过",
                f"{latest.timestamp.isoformat()} 收 {latest.close}",
            ))
    except APIError as exc:
        results.append(("IEX 最新日线 SPY", "失败", describe_error(exc, secrets)))

    # 5. SIP 权限（免费账户通常无权限，仅记录，不影响通过）
    try:
        sip_bars = get_bars(data_client, "SPY", utc(2024, 1, 2), utc(2024, 1, 6),
                            DataFeed.SIP, Adjustment.SPLIT, limit=5)
        results.append(("SIP 历史权限", "有权限" if sip_bars else "无数据",
                        summarize_bars(sip_bars)))
    except APIError as exc:
        results.append(("SIP 历史权限", "无权限（不影响原型）",
                        describe_error(exc, secrets)))

    # 6. raw 与 split 对照（NVDA 拆股前收盘，应约为 10 倍关系）
    split_close = raw_close = None
    try:
        split_bars = get_bars(data_client, "NVDA", utc(2024, 6, 7), utc(2024, 6, 8),
                              DataFeed.IEX, Adjustment.SPLIT, limit=1)
        raw_bars = get_bars(data_client, "NVDA", utc(2024, 6, 7), utc(2024, 6, 8),
                            DataFeed.IEX, Adjustment.RAW, limit=1)
        split_close = split_bars[0].close if split_bars else None
        raw_close = raw_bars[0].close if raw_bars else None
        if split_close and raw_close:
            ratio = round(raw_close / split_close, 2)
            results.append(("复权对照 NVDA 2024-06-07", "通过",
                            f"split {split_close} / raw {raw_close}，比值 {ratio}"))
        else:
            results.append(("复权对照 NVDA 2024-06-07", "无数据", "缺少 raw 或 split 行"))
    except APIError as exc:
        results.append(("复权对照 NVDA 2024-06-07", "失败", describe_error(exc, secrets)))

    # 写脱敏报告
    report_path = REPORT_DEFAULT
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Alpaca paper 凭据与行情权限验证",
        "",
        f"- 运行时间（UTC）：{now_utc.isoformat(timespec='seconds')}",
        "- API 端点：paper-api.alpaca.markets（dry-run/paper）",
        f"- Key 指纹：{mask(api_key)}",
        "- Secret：不记录",
        "",
        "## 检查结果",
        "",
        "| 检查 | 结果 | 说明 |",
        "| --- | --- | --- |",
    ]
    for check, state, detail in results:
        lines.append(f"| {check} | {state} | {detail} |")
    lines += [
        "",
        "## 备注",
        "",
        "- 本报告只记录脱敏信息，不含 key/secret。",
        "- SIP 无权限属于免费账户的预期结果，原型使用 IEX/split。",
        "- raw/split 比值应接近拆股比例（NVDA 为 10），用于确认复权参数生效。",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")

    for check, state, detail in results:
        print(f"[{state}] {check}：{detail}")
    print(f"\n报告已写入 {report_path}")

    return 0 if iex_ok and account.status == "ACTIVE" else 1


if __name__ == "__main__":
    sys.exit(main())
