# Marvel · Optiver 算法交易项目

[English](README.md) · [Devpost 项目页](https://devpost.com/software/marvel-bpsalm)

Marvel 是团队参加 **hackaTUM 2026 Optiver「Research to trade」赛道**的项目：从历史盘口、订单与成交数据中研究价格规律，在 Optibook 模拟交易所上与其他队伍及主办方机器人交易。

比赛包含 AMD、AVGO、CRWV、MU、NBIS、NVDA、SNDK、VRT 共 8 只股票，每只股票持仓限制为多空各 100 lots。正式赛为重置持仓与 PnL 后的 30 分钟实时交易，评审同时考虑收益、风险、交易方法和创新性。[官方课件](HackaTUM%20November%202026.pdf)

## 我们构建了什么

- **数据研究：** 记录市场数据，研究跨股票领先滞后、盘口和成交方向，评估成交后的价格表现。
- **预测模型：** 用可在线更新的 Ridge 回归，结合离线梯度提升树，预测短期价格变化。
- **执行与风控：** 根据预测、流动性及持仓生成订单，管理退出、消息预算、回撤和利润回吐。
- **研究扩展：** `trade_04/05` 加入分钟级均值回归和目标库存；本地回放工具用于比较不同策略与执行方式。

## 比赛终版：`trade_03`

**团队最终参赛版本是 [trade_03.py](your_optiver_workspace/market_maker/trade_03.py)。** 主要研究并交易三组关系：**NVDA → SNDK、AVGO → NBIS、MU → CRWV**。

模型预测跟随股未来约 5 秒的价格变化，当估值相对对手报价有足够优势时，用 IOC 限价单主动成交。程序按整秒、半秒附近的事件时机唤醒，在约 60 毫秒的窗口内允许更积极的交易；仓位随信号强度调整，再通过被动报价或主动减仓退出。

保存的终版允许三只跟随股各持有最多 100 lots，并配置了 NBIS 50 lots 多头底仓；实际运行取决于启动参数。底仓属于额外的方向判断，可用 `--set 'core_pos={}'` 关闭。双边做市默认关闭。

`trade_04/05` 是扩展分支，编号更大不代表最终参赛版本，也不会自动继承终版的底仓和分股票参数。

## 实验结果说明

已保存的 29 会话基线审计中，在相同冲击成本参数 0.5 下，`03` 快照累计模拟 PnL 为 **4,098.7**，`trade_04` 为 **4,757.4**，两者最差单会话回撤均为 **131.0**。[审计记录](your_optiver_workspace/market_maker/trade_05_audit_results.jsonl)

这些是历史回放结果，不是正式赛成绩，也不是对当前终版重新运行得到的结果。盘口快照、模拟排队和冲击成本存在近似，0.2 秒级数据不能充分验证毫秒级执行优势。

## 从哪里开始阅读

| 内容 | 入口 |
|---|---|
| 比赛终版 | [trade_03.py](your_optiver_workspace/market_maker/trade_03.py) |
| 快慢双层研究 | [trade_04.py](your_optiver_workspace/market_maker/trade_04.py) |
| 训练与回放 | [trade_23_train.py](your_optiver_workspace/market_maker/trade_23_train.py)、[trade_23_sim.py](your_optiver_workspace/market_maker/trade_23_sim.py) |
| 执行修订与审计 | [trade_05_edit.py](your_optiver_workspace/market_maker/trade_05_edit.py)、[trade_05_audit.py](your_optiver_workspace/market_maker/trade_05_audit.py) |
| 独立平仓 | [flatten.py](your_optiver_workspace/market_maker/flatten.py) |

策略演进：规则型做市与领先滞后 → `trade_22/23` 多因子模型 → `trade_01/02` 仓位与执行调整 → `trade_03` 事件择时；另一条研究分支发展为 `trade_04/05` 快慢双层及 `trade_05_edit` 执行修订。完整分类、环境和运行命令见[英文 README](README.md)。

运行需要 Python、NumPy 和 Optibook SDK；训练与回放还需要 Pandas，并将 `your_optiver_workspace/` 加入 `PYTHONPATH`。同一团队只有一个交易所连接，`--dry-run` 也会连接；断开只撤单，不清持仓。独立平仓后应检查实际剩余持仓。

按主办方要求，代码应保存在私有仓库中，对外分享 Devpost 项目页。[代码分享说明](PLEASE_KEEP_CODE_PRIVATE.txt)
