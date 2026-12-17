# 最小补丁登记

基线：`vendor/freqtrade-stocks`，commit `ada60f83271f27df84e8bf022d8b93798b8e55fd`。
规则：任何对 `vendor/` 的修改都必须先在本文件登记，补丁文件放在本目录，附回归命令与结果；未登记的本地修改不得进入回测。

## P-01：回测不补齐非交易日

- 文件：`freqtrade/optimize/backtesting.py`，主数据 `history.load_data(...)` 调用（约 364-375 行）。
- 现状：未传 `fill_up_missing`，默认 `True`；`converter.py` 会 resample + ffill，把周末、假日、停牌补成前收盘、零成交量的可交易 bar。
- 改动：在调用中增加 `fill_up_missing=False`。
- 影响：回测数据只包含真实交易日行；`startup_candles` 仍由 `load_data` 的 `startup_candles` 参数处理。
- 回归：Task 9 场景"周末/假日/停牌"；同一数据在补丁前后交易数对比，补丁后不应出现非 session 日期上的开仓。
- 状态：已应用，当前 vendor diff 与登记补丁一致；现有样例通过，新增 session/时钟问题仍需回归，见 成果复核（本地历史记录）。

## P-02：跳空止损按开盘价成交

- 文件：`freqtrade/optimize/backtesting.py`，`_get_close_rate_for_stoploss`（约 597-649 行）。
- 现状：多头保护价低于或等于当根最高价时直接返回保护价。若开盘已低于保护价、盘中反弹穿过保护价，会按保护价成交，高于开盘价且可能高于当天可实现价格。
- 改动：多头分支在原有"保护价高于最高价 → 开盘价"之外，增加"开盘价低于保护价 → 开盘价"。
- 回归：Task 9 场景 A（保护 95、open 90、high 92、low 88 → 90）与场景 B（保护 95、open 90、high 98、low 88 → 90）。
- 状态：已应用，当前 vendor diff 与登记补丁一致；跳空 A/B 已有结果，市价单/滑点成交分支仍需补充，见 成果复核（本地历史记录）。

## P-03：研究成本进入资金路径

- 文件：`freqtrade/optimize/backtesting.py`。
- 现状：适配器 `get_fee()` 恒为 0；Freqtrade 原生回测不模拟本项目定义的逐单最低费用与滑点。
- 实现：`set_fee()` 读取 `research_cost_model`、`research_fee_pct`、`research_fee_min`、`research_slippage_bps`；入场价乘 `(1+bps)`、退出价乘 `(1-bps)`。`research_entry_amounts()` 求解 `N + max(m, f×N) ≤ B`，数量向下取整后按**实际成交额**重算费用，费用四舍五入到分（ROUND_HALF_UP）；`fee_open`/`fee_close` 使用该笔实际费率，现金与后续订单同步变化。
- 配置：`user_data/configs/base.json` 中 `research_cost_model=true`、`research_fee_pct=0.0005`、`research_fee_min=0.20`、`research_slippage_bps=5.0`。
- 回归：HoldSample 合成回测，入场成交额 99950.02、费用 49.98（`max(0.20, 99950.02×0.0005)` 四舍五入到分），重算与 `profit_abs` 差异 0.00；窄振幅场景滑点买单仍成交；止损 A/B 退出 89.96。
- 状态：已应用，见 `0002-research-execution.patch`。

## P-04：无凭据的离线回测

- 文件：`freqtrade/exchange/alpacastocks.py`。
- 现状：适配器构造时强制要求 Alpaca key/secret，即使 `runmode=backtest` 且行情已落盘。
- 实现：`runmode=backtest` 且缺少凭据时使用占位凭据，并用白名单构建最小 markets；`reload_markets` 走 `_build_offline_markets()`，不访问 Alpaca API。有凭据时行为不变。
- 回归：无 key 环境下 HoldSample/EdgeCaseStop 回测可运行；有 key 的 dry-run/live 路径未改变。
- 状态：已应用，见 `0002-research-execution.patch`。

## P-05：股票 session 事件时间

- 文件：`freqtrade/optimize/backtesting.py`，`_row_event_time`、`stock_session_open` 及各交易时间写入点。
- 现状：全局循环时钟从 timerange 起点按固定 24 小时递增，与日线 bar 的纽约日界错位；交易记录可能用 01-16 的价格却写入 01-17 的时间。
- 实现：股票日线且未启用 detail 时，事件时间取 bar 所属纽约 session 的 09:30 ET，自动处理夏令时；入场、退出、订单成交和交易关闭统一使用该时间。
- 回归：BASE-01 的退出从 01-17 04:00 UTC 修正为 01-16 14:30 UTC；入场 2023-10-23 13:30 UTC（EDT）；`stock_session_open` 冬/夏令时单测通过。
- 状态：已应用，见 `0002-research-execution.patch`。

## P-06：市价单成交判定

- 文件：`freqtrade/optimize/backtesting.py`，`market_order_fills`、`_get_order_filled`。
- 现状：所有订单都要求成交价落在 K 线 low/high 内；加滑点后，平价或窄振幅 K 线上的市价单会被静默拒绝或推迟。
- 实现：`market` 订单按研究模型无条件成交；`limit` 订单仍要求价格落在历史区间内。
- 回归：open=high=low=close=100.01 的窄振幅场景，滑点买单 100.06 成交；限价单区间判定不变。
- 状态：已应用，见 `0002-research-execution.patch`。

## P-07：Alpaca 资产与市场接口兼容

- 文件：`freqtrade/exchange/alpacastocks.py`。
- 现状：
  - Alpaca 资产列表出现新交易所代码 `TXSE`，alpaca-py 0.44.0 的 `AssetExchange` 枚举不认识；`get_all_assets()` 对全量资产做 pydantic 校验时整批抛 `ValidationError`，适配器无法启动。
  - `Stockexchange` 基类不是完整 `Exchange`，缺少 `get_tickers()` 与 `market_is_spot/margin/future()`；`get_markets()` 签名也不接受基类的 `base_currencies`/`quote_currencies` 等参数，`list-markets` 无法调用。
- 实现：
  - 新增 `_ensure_asset_exchange_compat()`：为 `AssetExchange` 安装 `_missing_`，动态补齐未知交易所代码；在创建 `TradingClient` 前调用，可重复执行。
  - `get_markets()` 改为薄包装：调用原加载逻辑 `_load_markets()` 后按基类参数过滤；`reload_markets()` 改调 `_load_markets()`。
  - 补充 `get_tickers()`（委托 `fetch_tickers()`）与 `market_is_spot/margin/future()`。
- 回归：`tests/test_alpaca_asset_compat.py` 5 项；真实账户下资产解析与接口调用通过。`list-markets` 会遍历全部约 3.3 万个资产并逐票询价，不适合作为本项目验证命令；`download-data` 下载 SPY 2024-01-02–01-09 共 6 根日线成功。
- 状态：已应用，见 `0002-research-execution.patch`；N0 的 44 项之外新增 5 项，全量 49 项通过。

## P-08：股票日线预热按交易日扩展

- 文件：`freqtrade/optimize/backtesting.py`，`_load_bt_data`。
- 现状：`startup_candle_count=200` 时按 200 个**自然日**加载预热；日线一年约 252 个交易日，200 自然日只有约 143 根，SMA200 预热耗尽后回测报 `No data left after adjusting for startup candles`。
- 实现：股票日线把加载用预热根数乘 1.6（约 320 自然日），保证覆盖 200 个交易日；策略实际预热根数仍由 `required_startup` 控制。
- 回归：真实 SPY 2023–2024 数据，BASE-01 不再报错；2024 计分区间有交易。
- 状态：已应用，见 `0003-research-execution.patch`。

## P-09：计分起点不被预热提前

- 文件：`freqtrade/optimize/backtesting.py`，`_sync_pair_index` 与 `backtest_one_strategy`。
- 现状：预热扩展后，`trim_dataframe` 从数据头部固定丢弃 `required_startup` 根，计分起点被提前到预热结束日（2023-12），而不是用户指定的 timerange 起点（2024-01-02）。
- 实现：`_sync_pair_index` 统一跳过早于当前 bar 的预热行（不再仅限 dynamic pairlist）；回测 `start_date` 取 `max(裁剪后数据起点, timerange 起点)`。预热行仍保留在数据中，供信号 shift 使用。
- 回归：`_sync_pair_index` 单元测试；真实 SPY 2024Q1 回测首笔交易不早于 2024-01-02，计分区间为 2024-01-02 至 2024-03-28。
- 状态：已应用，见 `0003-research-execution.patch`。

## P-10：主 candle 回调可见截止

- 文件：`freqtrade/optimize/backtesting.py`，`time_pair_generator` 的 `_set_dataframe_max_date`。
- 现状：主 candle 的 DataProvider 截止使用全局循环时钟；预热后该时钟滞后，`confirm_trade_entry` 能看到当天尚未收盘的 bar（D2 反例：4% 跳空在 200 根预热下被放行）。
- 实现：主 candle 改用 `_row_event_time(row)`（股票为 session 开盘 09:30 ET）设置截止；detail 分支仍用 detail 时间。
- 回归：`tests/test_callback_visibility.py` 2 项；200 根预热与无预热均拒绝 4% 跳空，关闭过滤的对照仍成交。
- 状态：已应用，见 `0004-research-execution.patch`。

## P-11：研究配置的整数股数量步长

- 文件：`freqtrade/optimize/backtesting.py`，`_enter_trade` 的研究成本分支。
- 现状：`research_entry_amounts` 使用交易所精度（离线市场为 1e-9），即使策略按整数股计算预算，最终订单仍是碎股（例如 12.98700974），与辅助引擎的整数股契约不一致。
- 实现：新增配置 `research_share_step`；仅当 `research_cost_model` 启用时，用它作为数量步长传给 `research_entry_amounts`。未配置时沿用交易所精度，其他模式行为不变。
- 回归：`tests/test_str01_native.py` 的预算测试（81 股）与 IEX GOOGL 正例（13 股、费用 4.77、利润 457.948）；无配置时原碎股行为保留。
- 状态：已应用，见 `0005-research-execution.patch`。

## P-12：研究模式入场排序接点

- 文件：`freqtrade/optimize/backtesting.py`，新增 `_research_sorted_pairs`，在 `time_pair_generator` 的 pair 循环前调用。
- 现状：回测按 pairlist 顺序处理同日入场，无法按策略的 126 日收益排序，与辅助引擎的分配规则不一致。
- 实现：配置 `research_entry_sort`（默认关闭）；开启且未启用 detail 时，调用策略的 `backtest_entry_priority(current_time)`，按分数降序、代码升序重排 pair。默认模式、加密货币、detail 模式行为不变。
- 回归：P05 合成回测开启时买入 F,E,D,C,B，关闭时买入 A,B,C,D,E；默认配置未开启。
- 状态：已应用，见 `0006-research-execution.patch`。排序作用于整个 pair 循环，同日退出顺序也受影响，需继续验证。

## P-13：X4 隔离股票日线研究调度路径

- 文件：`freqtrade/optimize/backtesting.py`。
- 现状：逐 pair 的 `backtest_loop` 无法保证“开盘退出 → 同批入场 → 日内止损”的全局阶段；日内止损会提前释放容量（P06），同日退出顺序随 pairlist 改变。
- 实现：新增配置 `research_session_scheduler`（默认关闭）和可选 `research_session_log`。开启且 `backtest()` 进入隔离路径时：
  - 先拒绝非 alpacastocks、非 1d、detail、做空、非现货、动态 pairlist、position stacking、非市场单、持仓调整、移动止损、自定义 ROI/退出、普通保护位、可触发 ROI 和缺少 `backtest_entry_priority` 的配置；
  - 为全部 pair 先同步 DataProvider 可见边界，冻结上一已完成 session 的收盘、现金、持仓和权益；
  - 按“开盘退出（挂起意图、终端、跳空止损、前日趋势）→ 按 `backtest_entry_priority` 排序的同批开盘入场 → 剩余持仓日内止损 → 收盘估值”执行；
  - 复用 `_enter_trade`、`_exit_trade`、`_process_exit_order`、LocalTrade、费用和钱包，不另建资金账本；
  - 补出终端 session（默认路径最后一根 bar 由 `handle_left_open` 处理）；终端无报价持仓保留为未清算；
  - 退出意图在无有效开盘报价时挂起，下一有效开盘优先执行，等待期间不重入。
- 回归：`tests/test_research_scheduler.py` 19 项；P01–P09 完整原生回测与辅助引擎逐单对账见 报告 28（本地历史记录）。关闭开关时原路径与既有 77 项测试不变；P06 旧路径仍复现 B 同日入场。
- 状态：已应用，见 `0007-research-execution.patch`。

## 补丁文件

- `0001-research-execution.patch`：首轮 P-01–P-04，历史快照。
- `0002-research-execution.patch`：P-01–P-07，历史快照。
- `0003-research-execution.patch`：P-01–P-09，历史快照。
- `0004-research-execution.patch`：P-01–P-10，历史快照。
- `0005-research-execution.patch`：P-01–P-11，历史快照。
- `0006-research-execution.patch`：P-01–P-12，第四轮历史快照，SHA256 `4d91695e42de6bc6451b394b509c55eee3d70cc4caf89d2b97ea64a1fe9a1cea`。
- `0007-research-execution.patch`：当前有效补丁，包含 P-01–P-13，基线 commit `ada60f83271f27df84e8bf022d8b93798b8e55fd`；SHA256 `a56e110e24721f8c98fb60ef75ac1f14ddfec4c9edbdc861555c336b22b3dbfe`。

## 补丁生成方式

应用修改后，用以下命令生成并保存 diff：

```bash
git -C vendor/freqtrade-stocks diff > patches/0007-research-execution.patch
```

恢复补丁：

```bash
git -C vendor/freqtrade-stocks apply ../../patches/0007-research-execution.patch
```

补丁文件必须包含基线 commit；升级 `vendor/` 前先检查补丁是否仍适用。
