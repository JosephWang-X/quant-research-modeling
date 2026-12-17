# 复现指南

## 1. 依赖与离线回测

使用 Python 3.13 创建并激活虚拟环境，安装 `requirements-research.txt`。首页的合成行情示例可以验证数据格式、费用和净值计算。

## 2. 固定 Freqtrade 研究环境

当前原生对账依赖 Freqtrade 股票 Fork 的 commit `ada60f83271f27df84e8bf022d8b93798b8e55fd` 及累计补丁 0007。执行以下命令前需激活虚拟环境。

```bash
git clone https://github.com/Immortality-IMT/freqtrade-for-stocks-and-forex.git vendor/freqtrade-stocks
git -C vendor/freqtrade-stocks checkout ada60f83271f27df84e8bf022d8b93798b8e55fd
git -C vendor/freqtrade-stocks apply ../../patches/0007-research-execution.patch
python -m pip install -e ./vendor/freqtrade-stocks
python -m pip install -r requirements-research.txt
python -m pytest tests/ -q
```

原研究环境采用 Windows，部分原生回归调用 `freqtrade.exe`，因此完整回归以 Windows 为验证平台。Windows 上建议使用较短的仓库路径（例如 C:/dev/quant-research-modeling），避免原生测试的多层输出目录触及系统路径长度限制。普通研究引擎和合成行情示例使用跨平台 Python 代码。TA-Lib 及上游依赖的安装要求以固定版本的说明为准。

## 3. 自行准备真实行情

复制 `.env.example` 为本地 `.env`，填入本人 Alpaca 凭据。示例配置默认 `dry_run=true`。数据脚本只拉取行情。按下列顺序构建数据：

1. 从 [社区 S&P 500 历史成分源](https://github.com/fja05680/sp500) 获取 CSV，使用当时的快照及 [官方调仓补充](experiments/e021b_1_membership_updates.json)；复现历史结果需锁定相同来源版本。
2. 执行 `python scripts/e021b_1_membership.py --csv user_data/data/sp500_membership/sp500_historical_components.csv --official-changes experiments/e021b_1_membership_updates.json`。
3. 执行 `python scripts/e021b_1_download.py --workers 4` 下载并核对 SIP 日线，然后按数据验收报告运行清洗、补充行情和验收流程。
4. `scripts/strategy_engine.py --help` 列出 STR-01、STR-02、BASE-03 的命令参数。使用同一股票池和 [现金公司行动规则](experiments/e021b_1_cash_actions.json)。
5. 在 E021B-1 的验收结果、成员表和行情基础上，准备 SPY 和各板块 ETF 以及 `scripts/str03_sector_data.py` 所生成的历史分类快照，用 `scripts/str03_sector.py --help` 核对 STR-03 所需输入。

具体数据来源、口径、缺价、退市和板块验证见 [E021B-1 数据验收](reports/34-e021b-1-universe-data-and-first-run.md)、[修订结项](reports/36-e021b-1-closeout.md) 与 [STR-03 报告](reports/37-str03-jlaw-sector-pilot.md)。

历史报告中标为本地历史记录的证据需要自行按实验登记重建。公开仓库提供聚合指标和可运行代码；完全复现既有实证结果还需要取得相同的原始行情及历史成员快照。
