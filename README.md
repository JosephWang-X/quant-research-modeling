# 美股量化策略研究 · Quant Research Modeling

[![License: GPL-3.0](https://img.shields.io/badge/License-GPL--3.0-blue.svg)](LICENSE) [![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)

一个以 Python 和 Freqtrade 为基础的美股日线量化研究项目。把交易员公开的突破、回调和强势板块思路转化为明确的规则，与普通基准比较扣费后收益、回撤和资金占用。

## 研究结果

首期研究覆盖 2024-01-02 至 2026-09-30，共 689 个交易日，运行名单包含 604 只有历史行情的股票。所有收益为模拟账户扣费后的区间总收益。

| 策略 | 已完成交易 | 总收益 | 最大回撤 |
|---|---:|---:|---:|
| STR-01 · Mark Minervini 风格突破 | 16 | +1.21% | −1.44% |
| STR-02 · Martin Luk 风格回调 | 543 | −13.69% | −18.75% |
| STR-03 · J Law 风格板块筛选 | 88 | +1.83% | −2.51% |
| STR-03 的同条件普通突破对照 | 163 | +4.79% | −2.86% |

板块筛选将平均资金占用从 17.76% 降到 9.34%，本轮收益也低于匹配对照。STR-01 样本较少，STR-02 的当前日线实现录得亏损，三套策略均有待独立样本外验证。

[完整结果总结](reports/38-three-trader-strategy-summary.md) · [研究报告目录](reports/INDEX.md) · [机器可读指标](reports/results.json)

## 快速体验（离线，无 API Key）

需要 Python 3.13。以下命令在仓库根目录执行，使用项目自己的虚拟环境。

```bash
git clone https://github.com/JosephWang-X/quant-research-modeling.git
cd quant-research-modeling
python -m venv .venv
```

激活虚拟环境，Windows PowerShell 使用 `.\.venv\Scripts\Activate.ps1`，Linux/macOS 使用 `source .venv/bin/activate`。

```bash
python -m pip install -r requirements-research.txt
python scripts/make_synthetic_data.py --scenario hold --out-dir user_data/data/demo
python scripts/base00_buyhold.py --data-dir user_data/data/demo --symbol SPY/USD --start 2024-01-02 --end 2024-01-13 --out user_data/backtest_results/demo.json
python -m pytest tests/test_base00.py tests/test_base02.py tests/test_check_data.py tests/test_strategy_engine.py tests/test_universe_membership.py tests/test_str03_sector.py -q
```

示例行情由代码合成，执行结果写入 `user_data/backtest_results/demo.json`。真实行情、Freqtrade 原生回测和整套研究环境的配置请参见 [复现指南](REPRODUCING.md)。

## 项目结构

| 目录 | 内容 |
|---|---|
| [scripts/](scripts/) | 数据生成、校验、历史股票池、策略引擎、回测及对账 |
| [user_data/strategies/](user_data/strategies/) | Freqtrade 原生策略与执行层探针 |
| [user_data/configs/](user_data/configs/) | 可公开的离线配置模板 |
| [patches/](patches/) | 固定 Freqtrade Fork 的股票日线执行补丁 |
| [experiments/](experiments/) | 预先固定的策略、参数及验收口径 |
| [reports/](reports/) | 研究报告、聚合回测指标和结论 |
| [tests/](tests/) | 策略、时序、成本、现金账本与数据边界回归 |

[交易员公开方法与策略](交易员方法与策略.md) · [资料来源与事实核查](资料来源与事实核查.md)

## 研究范围与许可

股票池基于社区历史成分及已核对的官方调仓。行情使用 Alpaca SIP 拆股复权日线，现金股息未纳入，历史成员及板块分类仍存在数据边界。本项目发布代码、规则及聚合研究指标。行情与逐笔输出需要使用者按数据供应方条款自行取得并生成。

代码采用 [GNU GPL-3.0](LICENSE)，与 [Freqtrade 股票 Fork](https://github.com/Immortality-IMT/freqtrade-for-stocks-and-forex) 的开源许可证兼容。第三方数据、交易员资料及引用材料保持各自权利。详见 [第三方来源](NOTICE.md) 和 [安全说明](SECURITY.md)。

欢迎通过 Issue 或 Pull Request 讨论研究规则、数据质量及回测复现。
