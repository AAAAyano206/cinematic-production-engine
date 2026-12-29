# 接触观测、方法改写与负迁移

[预登记](plan.md) · [独立种子承诺](commit.sha256) · [研究边界](review/scope.md) · [机制参考](review/literature.md)

## 第一轮　观测端

[三种开发系统](review/source.md)与[两种留出系统](review/target.md)都实现了接触时长、力与位移、冲量、耗散能、回弹速度和全部积分状态时序。开发端三系统各三批，峰值预测目标不变。[完整样本与数值记录](results/)包含两档求解频率下各三个完整工况，开发脚本对其中 18 个响应和旧积分器逐值比对。留出尚未运行。

[独立量纲审查](review/physical.md)发现两种更新次序。节点 j 时刻为 j / hz，载荷对应第 j 个更新区间。源系统位移取 j，带和柱取 j+1，速度取 j。采用原生力位移配对，禁止按下标跨任务对齐。持续时间累计正载，冲量包括静载，零回弹另记是否已分离。耗散能不包括可恢复储能。所有通道只在本系统内做统计。没有将这些仿真值当成实测材料标定。

[泄漏审计](review/audit.md) · [独立验证预案](review/prior.md) · [采集程序](code/collect.py)

[主仓完整依赖与历史](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-sensing)。执行请使用主仓相对路径。
