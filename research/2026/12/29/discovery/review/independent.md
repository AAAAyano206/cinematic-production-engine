# 车辆子系统响应面首轮独立复核

**判决：L4 不成立，本轮退回，阶段未放行。** 三次改写真正改变了部署方法，逐格门槛依次通过 **14/16、8/16、8/16**。三步和全部对照同时通过为 **0/16**。终代对切断继承、无继承重启和传统选点接终代拟合的逐格 2% 门槛均为 **0/16**。

## 封存和原始记录

- `90d4896392ef81f2c53b6f5d2c19e922e9918df1` 的清单与现有字节一致，清单 SHA-256 为 `ac5056ce9c33411e6c94a89a575f3bbe7e5c3f7be824a87b3db77a050948e578`。核对 **18/18** 个文件、**11/11** 项物理依赖及工具链标识。两枚原值按原序与本轮承诺和开盲记录匹配，报告不含原值。
- 独立重建两批种子的四条派生流，逐项匹配四个原始包的 **24 个起点、192 个候选点和 128 个评价坐标**。同工况的四格按材料和时钟配对。四包的规范化内容摘要与预测锁及观测文件引用一致。封存代码先写完预测包和预测锁，再计算评价真值。每臂实际收到 48 个训练标签，重叠补采点的响应一致。按四包唯一补采点及评价计数复算 **1,427 次**。
- 在禁用模拟与写入的纯算法复现中，重建全部开发搜索分支、同亲代对照、19 臂选点和 **9,728/9,728** 条预测。开发源标签只有悬架和轮胎。四包逐格误差的均值、95 分位、最大值及负位移计数均与落盘裁判一致，负位移计数全为零。本次未重跑物理，未更换题目。

## 三次改写与逐格得失

程序依次从开发误差选出 **悬架仅改材料、轮胎同时改材料和时钟、轮胎仅改材料**。三次接纳分别引入残差驱动平方特征与方差／分歧选点、继续组合特征并换用有理核及分歧／材料选点、输出驱动特征与平滑核及覆盖／分歧选点。三次改写都改变四包实际购买的样本。两次后续开发拒绝后按规则停止。同亲代 `direct`、`old`、`erased` 均未找到合格改写而回退至 m2，和 `no-memory` 的选点、预测完全相同，不能计为额外的独立证据。

下表百分比为每步均值降幅，负值表示变差。括号列出未达门槛项，M 为均值、P 为 95 分位、W 为最大值。对照栏列出在该格未被 m3 降低均值至少 2% 的全部对照。A 代表 no-memory、direct、old、erased 四个同输出对照。格序为基准、仅时钟、仅材料、二者。

| 批和任务 | 格 | m0→m1 | m1→m2 | m2→m3 | 未达标对照 |
| --- | --- | ---: | ---: | ---: | --- |
| 1 impact | 基准 | 49.82% | 11.05%（P） | 19.01% | classic、cut、restart、frozen、passive、classic-design、parent-design、parent-fit |
| 1 impact | 时钟 | 49.49% | 8.26%（P） | 22.47% | cut、restart、frozen、classic-design、parent-design、parent-fit |
| 1 impact | 材料 | 52.64% | 26.48% | 36.69% | cut、restart、fixed-topic、classic-design、parent-design |
| 1 impact | 二者 | 51.70% | 26.06% | 35.33% | cut、restart、frozen、fixed-topic、classic-design、parent-design |
| 1 roof | 基准 | 15.98% | 36.92% | −45.36%（MPW） | classic、cut、restart、A、passive、classic-design、classic-fit、parent-design、parent-fit |
| 1 roof | 时钟 | 15.16% | 30.36% | −39.68%（MPW） | classic、cut、restart、A、passive、classic-design、classic-fit、parent-design、parent-fit |
| 1 roof | 材料 | 27.17% | 2.63%（W） | −63.96%（MPW） | classic、cut、restart、A、passive、classic-design、classic-fit、parent-design、parent-fit |
| 1 roof | 二者 | 27.90% | 3.66%（W） | −69.54%（MPW） | classic、cut、restart、A、passive、classic-design、classic-fit、parent-design、parent-fit |
| 2 impact | 基准 | 65.51% | 17.05% | 38.49% | cut、restart、passive、classic-design |
| 2 impact | 时钟 | 63.48% | 16.76% | 29.96% | cut、restart、passive、classic-design |
| 2 impact | 材料 | 57.98% | 31.32% | 51.37% | classic、cut、restart、passive、classic-design |
| 2 impact | 二者 | 56.98% | 31.01% | 49.37% | classic、cut、restart、passive、classic-design |
| 2 roof | 基准 | 58.22% | −48.16%（MPW） | 7.92%（P） | classic、cut、restart、frozen、fixed-topic、classic-design、classic-fit、parent-fit |
| 2 roof | 时钟 | 52.98% | −36.56%（MPW） | 2.49%（P） | classic、cut、restart、frozen、fixed-topic、classic-design、classic-fit、parent-fit |
| 2 roof | 材料 | 21.13%（W） | 2.53%（P） | −35.31%（MW） | fixed、classic、cut、restart、frozen、fixed-topic、A、classic-design、classic-fit |
| 2 roof | 二者 | 19.66%（W） | −4.39%（MP） | −31.69%（MW） | fixed、classic、cut、restart、frozen、fixed-topic、A、classic-design、classic-fit、parent-design |

终代相对各对照达标格数为 fixed 14，classic 5，cut 0，restart 0，frozen 9，fixed-topic 10，A 各 10，passive 7，classic-design 0，classic-fit 8，parent-design 7，parent-fit 8。

## 配对区间与范围

从原始误差独立执行两种批间配对假设下各 200,000 次整块重抽。按两任务、双尾构造 99.9% 名义区间，全部与裁判一致。下表单位 mm，正值有利终代。没有一个对照在两任务的下界同时为正。

| 对照 | impact | roof |
| --- | --- | --- |
| fixed | [0.99161, 1.53981] | [−0.06671, 0.15173] |
| classic | [−0.07290, 0.09359] | [−0.16131, 0.02599] |
| cut | [−0.22232, −0.11288] | [−0.22854, −0.01609] |
| restart | [−0.20923, −0.09428] | [−0.18927, −0.00333] |
| frozen | [−0.04842, 0.09095] | [−0.05277, 0.14283] |
| fixed-topic | [−0.02754, 0.07773] | [−0.04004, 0.16946] |
| m2 和 A | [0.08457, 0.24683] | [−0.19320, −0.01834] |
| passive | [−0.03110, 0.24973] | [0.02271, 0.40389] |
| classic-design | [−0.09317, 0.04496] | [−0.20574, −0.03051] |
| classic-fit | [0.01499, 0.38019] | [−0.17355, −0.00167] |
| parent-design | [−0.02191, 0.08946] | [−0.09416, 0.05717] |
| parent-fit | [0.05027, 0.17333] | [−0.10142, 0.00017] |

自主性体现在预设任务和语言内自行选失效格、构造编辑器、采样和接纳。代码重写层是可执行的方法程序，任务族、语法、求解器、搜索预算和裁判由研究者预先给定。整族留出只有 impact 一个模拟族。roof 是同引擎新题。时钟变化用同一预测在两频率比较，只解释为频率干预下的误差稳健性。区间适用于给定两批与两任务，不外推到新任务族，也不对全部对照同时覆盖。切断继承在两任务整体优于终代，roof 终代相对亲代反退，因此本轮不支持持续跨任务元学习。跨模板待验证。
