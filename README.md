# hackaTUM 2026 · Optiver Research to Trade

本仓库保存团队在 Optibook 模拟交易所上的策略代码、模型、市场记录和离线研究工具。主要研究三组股票的领先滞后关系：NVDA → SNDK、AVGO → NBIS、MU → CRWV。

**比赛终版为 `trade_03.py`**，这是团队确认用于最终竞赛的版本。目录里同时保留 `trade_04.py`、`trade_05.py` 和 `trade_05_edit.py` 等扩展分支，文件名编号不代表最终参赛版本或经过验证的收益排名。代码注释中的回测数字属于当时的研究记录，本 README 不将其视为重新验证的结果。

代码按策略家族在下文分类。入口文件继续平铺于 `market_maker/`，以保留 `gbdt`、`trade_23`、`trade_23_sim` 等直接模块导入，以及回放工具的 `--bot` 模块名。

仓库应保持私有，具体要求见 [PLEASE_KEEP_CODE_PRIVATE.txt](PLEASE_KEEP_CODE_PRIVATE.txt)。

## 比赛背景与赛题

本项目参加的是 **hackaTUM 2026 的 Optiver「Research to trade」赛道**。参赛者在一个周末内研究市场数据、开发算法交易策略，并在 Optiver 提供的 **Optibook 模拟交易所**上，与其他队伍和主办方机器人实时交易。题目结合交易与量化研究、机器学习和数据科学，要求把研究结果落实为能够成交并管理风险的程序。

| 项目 | 本场比赛内容 |
|---|---|
| 交易标的 | AMD、AVGO、CRWV、MU、NBIS、NVDA、SNDK、VRT，共 8 只股票。 |
| 研究数据 | 历史订单、成交和订单簿快照，用于分析市场动态、估计公允价值及寻找价格规律。 |
| 交易方式 | 支持限价单（Limit）和立即成交否则取消单（IOC），允许卖空。 |
| 持仓限制 | 每只股票最多多头 100 lots 或空头 100 lots；订单设计需要考虑未成交挂单带来的潜在敞口。 |
| 比赛界面 | 实时排行榜、市场概览、订单簿和成交信息，用来观察市场及队伍表现。 |
| 正式竞赛 | 课件安排为正式赛前由主办方统一重置持仓与 PnL，再进行 30 分钟实时竞赛，队伍负责在重置后启动算法。 |
| 评审方式 | PnL 是重要指标，同时考虑交易方法、承担的风险和策略创新性。 |

赛题的主要任务可以分成三部分：

1. **Research：从数据建立估值。** 分析订单、成交和盘口，研究股票价格受哪些因素影响，并估计当前公允价值。
2. **Trade：把估值转化为交易。** 识别市场报价与自身估值的差异，决定何时挂单、何时主动成交，以及交易多少。
3. **Manage risk：管理持仓与退出。** 持续跟踪风险敞口，根据判断的可靠程度分配仓位，并为减仓、对冲或退出制定规则。

本仓库的实现沿着这条流程展开：`research/` 保存市场研究与数据工具，模型训练脚本把特征转化为短期价格预测，各版交易策略负责报价、执行和仓位管理。开头列出的三组领先滞后配对是团队从数据研究中识别并采用的策略假设，并非赛题直接给定的套利关系。

赛题摘要依据项目介绍及[官方比赛课件](HackaTUM%20November%202026.pdf)整理，交易标的和研究任务见第 15 页，持仓限制见第 16 页，正式竞赛安排与评审标准见第 23 页。

## 目录

```text
optiver-workspace/
├── README.md
├── AGENTS.md
├── api_reference.md
├── PLEASE_KEEP_CODE_PRIVATE.txt
└── your_optiver_workspace/
    ├── market_maker/          # 策略入口、共享模型、训练、回放、平仓与检查工具
    │   └── archive/           # 迁入终版时保留的工作区旧版
    ├── common/
    │   └── market_recorder.py # 共用行情与交易记录器
    ├── research/              # 数据下载、相关性研究、对冲研究、监控
    │   └── data/              # 历史盘口、成交及策略运行记录
    └── optibook_guides/       # 平台指南及 notebook 示例
```

## 策略分类

### 1. 做市与规则驱动的领先滞后策略

| 文件 | 分类 | 主要思路 |
|---|---|---|
| [mm_bot.py](your_optiver_workspace/market_maker/mm_bot.py) | 基础双边做市 | 以最优档 microprice 为参考，加入库存偏移，持续挂买卖限价单。 |
| [selective_mm.py](your_optiver_workspace/market_maker/selective_mm.py) | 单股票选择性做市 | 根据价差和成交后价格表现筛选报价方向；观察模式与提交订单模式分开。 |
| [comp_mm.py](your_optiver_workspace/market_maker/comp_mm.py) | 多股票选择性做市 | 扫描股票并选择活跃报价，结合方向信号、持仓及账户风险限制。 |
| [comp_mm_hybrid.py](your_optiver_workspace/market_maker/comp_mm_hybrid.py) | 混合做市 | 结合选择性被动报价、动态价格、有限 IOC 和风险门槛，支持可选库存对冲。 |
| [leadlag_mm.py](your_optiver_workspace/market_maker/leadlag_mm.py) | 规则型领先滞后交易 | 用跟随股与领先股的短期变化差估值，IOC 入场，再通过减仓报价退出。 |
| [mm_bot_15_40.py](your_optiver_workspace/market_maker/mm_bot_15_40.py) | 自适应领先滞后交易 | 在规则信号上加入历史校准、实时 beta/相关性、markout 门槛调整和分层风险控制。 |
| [target.py](your_optiver_workspace/market_maker/target.py) | 单独的多头短线分支 | 继承 `comp_mm`，以实际成交成本管理多头库存，按止盈、止损和持仓时间退出。 |

### 2. ML 短期预测与事件执行：`trade_*` 主线

| 文件 | 分类 | 相对前版的重点 |
|---|---|---|
| [trade_22.py](your_optiver_workspace/market_maker/trade_22.py) | 早期多因子线性模型 | 每股票、每预测周期使用离线先验和线上更新的 Ridge；输入包括盘口、订单流、自身收益及跨股票信号。 |
| [trade_23.py](your_optiver_workspace/market_maker/trade_23.py) | Ridge + GBDT 集成基线 | 对配置启用的模型混合线上 Ridge 与离线树预测；区分跟随股和其他股票门槛，按信号强度分配仓位。 |
| [trade_01.py](your_optiver_workspace/market_maker/trade_01.py) | 大仓位交易分支 | 沿用 `trade_23` 模型，增加仓位、下单量和退出目标，并增加利润回吐保护。 |
| [trade_02.py](your_optiver_workspace/market_maker/trade_02.py) | 考虑流动性的执行分支 | 在大仓位框架上限制单次 IOC 占可见流动性的比例，提供更小单量的 `--sensitive` 配置。 |
| [trade_03.py](your_optiver_workspace/market_maker/trade_03.py) | **比赛终版：事件时机执行** | 沿用集成模型，将唤醒与整秒/半秒事件窗口对齐，在事件窗口内调整门槛、扫单量和扫单深度。当前迁入版还包含分股票下单量及 NBIS 底仓配置。 |

这条主线主要通过领先股的信息预测跟随股未来约 5 秒的价格变化，用 IOC 捕捉有利报价，再以被动报价或主动减仓退出。模型也计算其他股票的信号；是否交易取决于实际配置和信号，不能仅按文件注释理解为硬性禁用其他五只股票。双边主动做市默认关闭。

### 3. 快慢双层与库存执行扩展

| 文件 | 分类 | 主要变化 |
|---|---|---|
| [trade_04.py](your_optiver_workspace/market_maker/trade_04.py) | 快慢双层策略 | 保留事件驱动快层，增加 `SlowFair`：以约 10 分钟滚动均值与 z-score 构造慢层目标，默认用于 AMD、MU；快层围绕目标仓位交易。 |
| [trade_05.py](your_optiver_workspace/market_maker/trade_05.py) | 更长持仓与更大慢层仓位 | 延续快慢双层，将快层最大持仓时间参数从 15 秒提高到 60 秒，并将慢层单股票目标手数从 15 提高到 40。 |
| [trade_05_edit.py](your_optiver_workspace/market_maker/trade_05_edit.py) | 执行与库存对账修订 | 保留 `trade_05` 的策略框架，修订撤单确认、库存接管、订单与仓位核对等执行流程；有独立测试和离线审计入口。 |

演进关系可按下面的顺序阅读：

```text
trade_22 → trade_23 → trade_01 → trade_02 → 工作区原 trade_03
                                                ├── trade_04 → trade_05 → trade_05_edit
                                                └── 当前 trade_03（团队比赛终版快照）
```

`trade_04/05` 是从此前的工作区版本演进的独立文件，不会自动继承此次迁入 `trade_03` 的 NBIS 底仓或分股票参数。不要把它们理解成对当前文件的 Python 类继承。

## 终版 `trade_03` 的迁入记录

2026-12-06，比对原 `optiver/trade_03.py` 与工作区同名文件后发现存在实质差异，已将原文件迁入当前 `market_maker/`，并将工作区旧文件完整保存在 [archive/trade_03_workspace_previous.py](your_optiver_workspace/market_maker/archive/trade_03_workspace_previous.py)。归档文件用于版本对照，不作为独立运行入口。

迁入版相对工作区旧版主要增加：

- CRWV 最大仓位从 60 提高到 100 lots；SNDK、NBIS 保持 100。
- SNDK、CRWV 的每级信号下单单位为 30 lots，配置的单次 IOC 上限为 100 lots；实际成交还受信号、流动性及风险容量限制。
- `core_pos={"NBIS": 50}`：增加 NBIS 多头底仓，快层使用相对底仓的持仓计算，并在硬限额检查时恢复真实持仓。

迁入后的 SHA-256：`E7CBF1D0C8CC1C3ADFC875F4334E909E6AEECD314A051918B8C13A1150B871AD`。归档旧版 SHA-256：`D9DFE14C141FB2A54D67F6550A0E16AE33A6BB4A4EE02743EDB1496DB102FDB9`。

底仓是一项额外的方向性配置。需要关闭时可使用 `--set 'core_pos={}'`。赛末策略退出围绕其仓位定义运行，不能将底仓自动视为已经清零；账户实际持仓以交易所查询为准。

## 模型、训练、回放与运行工具

| 文件 | 用途 |
|---|---|
| [gbdt.py](your_optiver_workspace/market_maker/gbdt.py) | 纯 NumPy 梯度提升树实现，供模型训练和推理使用；不是同名第三方 pip 包。 |
| [trade_23_model.json](your_optiver_workspace/market_maker/trade_23_model.json) | `trade_23` 及 `trade_01` 至 `trade_05_edit` 默认共用的模型，包含预处理、Ridge 先验及配置启用的树模型。 |
| [trade_23_model_2100.json](your_optiver_workspace/market_maker/trade_23_model_2100.json) | 另一份保存的模型快照；可通过 `--model` 显式选择。 |
| [trade_23_train.py](your_optiver_workspace/market_maker/trade_23_train.py) | 从记录数据估计 beta、提取特征、构造延迟标签并训练模型；主要导入 `trade_23` 和回放模块。 |
| [trade_23_sim.py](your_optiver_workspace/market_maker/trade_23_sim.py) | 离线交易所与历史回放；通过 `--bot` 选择策略模块，支持用 `SIM_IMPACT` 配置额外冲击成本。 |
| [trade_05_audit.py](your_optiver_workspace/market_maker/trade_05_audit.py) | 针对 `trade_05` 与修订版的离线对照，含延迟接收时间代理等评估方式。 |
| [trade_05_audit_results.jsonl](your_optiver_workspace/market_maker/trade_05_audit_results.jsonl) | 已保存的审计输出，需结合对应配置与数据理解。 |
| [test_trade_05_edit.py](your_optiver_workspace/market_maker/test_trade_05_edit.py) | 修订版订单与库存流程的离线测试。 |
| [test_inventory_hedging.py](your_optiver_workspace/market_maker/test_inventory_hedging.py) | 混合做市库存对冲相关离线测试。 |
| [flatten.py](your_optiver_workspace/market_maker/flatten.py) | 独立平仓入口：撤销相关挂单，以限定价格的 IOC 尝试退出真实持仓，最后打印剩余仓位。 |

`trade_22.py` 默认需要 `trade_22_model.json`，当前目录未包含该文件，也没有它注释中提到的 `trade_22_train.py`、`trade_22_sim.py`。应将它作为早期策略参考；要运行须另外恢复匹配模型与工具。`trade_23_model.json` 不能未经特征/格式核对直接替代它。

研究目录中的常用工具：

- [correlation_study.py](your_optiver_workspace/research/correlation_study.py)、[analyze_pairs.py](your_optiver_workspace/research/analyze_pairs.py)：股票相关性、领先滞后及参数研究。
- [hedge_model.py](your_optiver_workspace/research/hedge_model.py)、[hedge_pairs.json](your_optiver_workspace/research/hedge_pairs.json)：库存对冲研究及保存的参数。
- [download_history.py](your_optiver_workspace/research/download_history.py)：历史数据 API 下载入口，需要平台仍开放对应服务和认证。
- [recorder.py](your_optiver_workspace/research/recorder.py)：独立行情记录器，会占用交易所连接。
- [monitor.py](your_optiver_workspace/research/monitor.py)、[watch_bot.py](your_optiver_workspace/research/watch_bot.py)：读取本地记录或日志进行监控。
- [common/market_recorder.py](your_optiver_workspace/common/market_recorder.py)：被策略和记录器共用，统一写入 `research/data/`。

## 环境与运行入口

原比赛云端环境使用 `/opt/venv/bin/python`，预装 Optibook SDK，并自动提供连接认证和工作区导入路径。迁移到本地后需要自行恢复这些环境条件；本仓库中的指南和 API 文档不等于已安装的 SDK。

- 交易入口主要依赖 Python、NumPy 和 Optibook SDK。
- 训练、历史回放和部分研究工具还需要 Pandas；自定义 GBDT 不依赖 LightGBM、XGBoost 或 scikit-learn。
- `your_optiver_workspace/` 必须在 `PYTHONPATH` 中，才能导入 `common.market_recorder`。
- 具体 Python、NumPy、Pandas 和 SDK 版本应以原比赛环境为准；仓库当前没有锁定这些版本。
- 客户端接口见 [api_reference.md](api_reference.md)，原环境说明见 [AGENTS.md](AGENTS.md)。

PowerShell 中，从仓库根目录设置导入路径：

```powershell
$env:PYTHONPATH = "$((Resolve-Path .\your_optiver_workspace).Path);$env:PYTHONPATH"
Set-Location .\your_optiver_workspace\market_maker
```

Linux 中，从仓库根目录设置：

```bash
export PYTHONPATH="$PWD/your_optiver_workspace${PYTHONPATH:+:$PYTHONPATH}"
cd your_optiver_workspace/market_maker
```

下列命令中的 `python` 应指向安装好对应依赖的解释器；原云端可使用 `/opt/venv/bin/python`。这些是操作入口示例，本次整理没有运行它们。

### 离线入口

```bash
# 回放比赛终版，使用保存的默认模型
python trade_23_sim.py --bot trade_03

# 对照快慢双层和库存修订分支
python trade_23_sim.py --bot trade_04
python trade_23_sim.py --bot trade_05
python trade_23_sim.py --bot trade_05_edit

# 训练新的候选文件，保留原比赛模型
python trade_23_train.py --out candidate_model.json

# 修订版离线审计
python trade_05_audit.py validation --output audit_local.jsonl
```

训练集、调参集和最终测试集应按时间/会话隔离。回放依赖 `research/data/books_*.csv` 及对应成交记录；被动排队、市场冲击和价格更新时序均有近似，回放收益不能直接当作实时竞赛收益。特别是 0.2 秒级快照不能充分验证终版争取的毫秒级旧报价机会。

### 连接交易所的入口

```bash
# 仅计算信号，不提交订单；仍会建立连接
python trade_03.py --dry-run

# 30 分钟策略运行，使用脚本默认参数
python trade_03.py --duration 30

# 独立尝试平仓
python flatten.py
```

同一团队只允许一个交易所连接，启动另一个策略、独立 recorder 或平仓脚本会影响现有连接。断开连接会撤销挂单，但持仓仍需交易退出。`flatten.py` 限制成交价格并只重试有限轮，运行后需查看其打印的实际剩余持仓。

原始模型和研究记录用于保留比赛过程；运行时 `*_state.json`、日志等可重新生成，不能替代训练模型。旧策略中继承的说明文字可能引用另一版文件名或参数，选择版本时应以当前文件的 `CONFIG`、实现和实际启动参数为准。
