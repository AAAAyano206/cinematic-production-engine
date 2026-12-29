# 四秒顶框标定的程序继承

从训练误差生成修正项，写盘后由下一代加载。第三代因最差题恶化被拒，第四代退回第二代重开。清空系数后仅移植候选库，未见连续收益。

[四秒顶框标定的程序继承](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-recursion)　第四代 25/32 题误差在 1 mm 内，固定回归 29/32。递归改进未获支持，P1 不放行。

执行 `python3 -B reload.py` 复核 11 个程序在 32 道留出题上的 352 次输出。依赖 NumPy。保留提案程序和继承历史，不把开发赢家接入影片生产。

同一四秒模拟，开发 588 次物理调用，留出 448 次，分别用时 8.57、13.32 秒。A0 设计执行，程序自动返工，A5 独立复算，未训练视频模型。向新工况外推时，第四代平均误差 0.9372 mm，第一代 0.7181 mm。删掉候选库继承后两组均值更低。可重开条件为改变候选选择依据并事先封存新留出。跨模板待验证。

[开发记录](results/development.json) · [盲测](results/test.json) · [拒绝项](results/verification.json) · [预登记](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-recursion/plan.md)
