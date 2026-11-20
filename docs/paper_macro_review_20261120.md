# 2026-11-20 模拟盘与跨市场复盘

结论：本轮保留方向、回踩、净100目标及风险预算，只续审过期的SNDK/SK财报列表覆盖。没有新的成交证据支持调整宏观权重或推广11月15日研究候选。用户授权远程提交及停止后用当前代码恢复模拟盘。

目标：四账户原始本金合计4000 USDT不重置；股票新仓计划风险不超过min(20 USDT, 权益×2%)、执行压力预算不超过min(25 USDT, 权益×2.5%)；杠杆上限10倍。缺失行情仍拒绝新增，维护不回填历史决策。

## 账户和可执行性

北京时间21:10左右捕获：BTC 997.781577、MU 970.823671、SNDK 1007.823100、SK 1009.779857 USDT；全部空仓，合计3986.208205，累计-13.791795（-0.344795%）。与11月14日金融截面相同。各账户持久化最大回撤分别0.2732%、3.9697%、0.7702%、0.6970%，不相加当作组合回撤。

股票11月7日回踩规则启用后，MU/SNDK/SK独立机会19/7/10，曾ready为12/4/7，新增成交均为0。观察到流动性或最小数量拒绝的独立机会为5/1/0。ready仅表示经过部分确认，不代表满足所有执行检查；重复观测和各原因计数不能作为独立交易计数。审计还显示回踩确认、价格改善、数据完整性及入场价差等限制。

当前SNDK/SK明确由`stock_event_calendar_expired`阻断；MU仍为用户授权的`source_removed`，没有恢复其已移除来源。留存预算属于各自历史检查时刻，不冒充当前报价：MU所需1.25单位对参与率容量0.56；SNDK所需1.67对0.07；SK还存在风险预算不足。参与率容量不是盘口深度。延长信号时间不能修复容量不足，也没有据此放宽风险门槛。

## 宏观背景及处理

本轮独立下载接收时间约北京时间21:10—21:11，原响应、接收时间和SHA256保存在本机研究目录。日频统计与盘中报价分开，11月20日未完成日bar不当作当日收盘。

| 因素 | 核验数据 | 含义与处理 |
| --- | --- | --- |
| 美股/半导体 | 11月19日纳综23879.20（当日-2.2541%）、SOX9419.72（-2.4146%）；较11月13日分别-5.00%、-7.16%。MU690.44（当日-2.1027%） | 风险偏好和半导体趋势偏弱；保留多空对称确认和具名NQ前瞻过滤，不依据新闻直接翻转方向。 |
| 美债 | 11月19日官方2年4.76%、10年5.04%、实际10年2.88%；较13日-12/-11/-3bp | 利率仍高但本段下降，股票同时下跌，不能把近期弱势简单归因于美债继续上行。高实际利率可能限制估值，此为机制判断而非识别出的收益系数。 |
| 日债 | 财政省最新11月19日2年1.853%、10年2.870%、30年4.030% | 相较11月12日分别-0.4/+2.9/+5.6bp，长端压力与短端有差别；没有资金流和套息持仓数据，不宣称已证明去杠杆。日频资料不能满足盘中准入。 |
| 汇率 | 提供商11月19日DXY日bar103.900；20日采集时USDJPY约158.62，USDKRW约1338.88，后两者为未完成日bar | 日元升值可能增加套息波动，韩元走弱影响现金股的美元换算；不自动解释为干预或资本回流，现金股与USDT永续仍需区分。 |
| BTC | UTC11月19日完成日bar61901.82，较13日约-9.30% | 风险资产同步走弱，但本盘空仓，没有这一段实际持仓收益可归因。原美债/汇率/全球风险组保留；日债仍只读。 |

SNDK现金股存在公司行动：[官方SEC披露](https://www.sec.gov/Archives/edgar/data/2023554/000162828026068243/sndk-20261029.htm)为8拆1，预计11月20日开盘按拆分后价格交易。当前下载的11月19日历史收盘94.395已处于调整价格口径，不能与上次下载未调整的885.01直接相除认定暴跌89%。公司现金股拆分也不能直接映射为Aster永续的合约/数量调整；本次未改合约单位、历史K线或账户数量。继续依赖场所本身行情、基差、价差和流动性检查，不使用现金股绝对价格代替执行价格。

来源：[纳综](https://finance.yahoo.com/quote/%5EIXIC/history/)、[SOX](https://finance.yahoo.com/quote/%5ESOX/history/)、[MU](https://finance.yahoo.com/quote/MU/history/)、[SNDK](https://finance.yahoo.com/quote/SNDK/history/)、[美债名义](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_yield_curve&field_tdr_date_value=202611)、[实际利率](https://home.treasury.gov/resource-center/data-chart-center/interest-rates/TextView?type=daily_treasury_real_yield_curve&field_tdr_date_value=202611)、[日债CSV](https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv)、[USDJPY](https://finance.yahoo.com/quote/JPY=X/history/)、[USDKRW](https://finance.yahoo.com/quote/KRW=X/history/)、[DXY](https://finance.yahoo.com/quote/DX-Y.NYB/history/)、[BTC](https://finance.yahoo.com/quote/BTC-USD/history/)。

## 维护和验证

重新核对[Sandisk官方列表](https://investor.sandisk.com/news-events/events)与[SK官方IR列表](https://news.skhynix.com/en/category/ir/)，仅对当前已公告财报列表续审至北京时间11月24日00:00。SNDK列出的11月17日股东会、18日会议已在过去部分，下一个列出的会议为12月2日；会议不冒充财报电话会。SK列表仍显示10月28日Q3电话会/业绩和21日邀请。本次不声称完整公司行动风险覆盖，也没有推断实际公布分钟或电话会结束时间。

旧日历完整保存为`config/stock_event_calendar_before_20261120.json`；保留原事件、首次发现、覆盖起点、MU来源移除记录。新核验只从实际核验时刻生效，不补11月17日到核验时刻的缺口。WTI合约复核截止仍已过期，不自动换月；NQ、Brent、FX参考时段仍于纽约11月22日零点到期，国际事件模板仍过期，均不通过修改时间伪造覆盖。

相关回归134 passed，覆盖新核验前后边界、到期拒绝、事件与来源保全、MU移除、服务监督及机会审计；`run_paper_services.py --check`通过。停机时先关闭两个恢复任务触发，按创建时间/命令身份停止包装器及子进程，持进程锁保存102账户与421个历史/元数据文件。恢复使用原账本及`--require-existing`。本机证据目录`data/research/paper_macro_review_20261120/`，恢复后的实际存活、账本前缀保全和数据降级情况另存核验JSON，不把进程在线当作盈利验证。

## 实际恢复结果

运行变更提交`bf483cb`已推送远程main后，北京时间21:16—21:17通过原计划任务恢复主模拟盘、BTC信号生产器和只读观察器。21:17:30左右最终核验PASS：两项交易服务均healthy，原进程身份全部退出且只有一棵替换服务树；102账户、98取消账户原字节、历史前缀及策略源码指纹保全通过。四账户仍空仓，合计3986.208205 USDT。

SNDK/SK实际财报门槛已allowed，不再报日历过期；当前均为回踩确认丢失，MU等待回踩，不能把恢复来源解释为应当立即成交。两个恢复任务均Running。只读观察器心跳更新，状态仍degraded；已知WTI复核及国际事件覆盖限制保留。最终记录为`verified_live.json`、`runtime_health.json`。仓库原先已有的`paper_llm_review_20261020.json`本地CLI路径/哈希变更保留，启动配置校验通过，未纳入本次提交；没有替用户覆盖或重新选择审核模型。
