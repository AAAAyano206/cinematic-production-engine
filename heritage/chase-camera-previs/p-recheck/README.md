# 匀速纵向参照和操控摄影复验

[主仓镜头、前后对照与依赖](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-recheck/recovery)

同一四秒运动，测试跟拍时保留相对超前与落后，防止摄像机把制动抵消。control.py 复用原 1200 Hz 车辆积分与两倍采样复核。21 条候选有 14 条未满足原检查。pace.py 在车身跟随之上，按纵向相对于匀速参考车的位移补偿构图，不能等同于独立测速摄影机。对照原版 correct.py。角度扩大时车窗、门面和底盘仍受有限视图约束。跨模板待验证。

按主仓 recovery 目录结构执行。这里为源码和试验快照。trials.json 对应 R12。两轮自动机位调整与原速影片均在主仓，不能用轮相分数取代视觉验收。

R13 另加固定后轮和等距路标复验，使用 rail.py、ladder.py。三条联合组镜头不是自动保留片，需另看全车原速。

R14 按每条轮迹的实际推进位置限制显现，同时增加弧线机位。首读的轮后长黑带消失，打轮方向、掉速与恢复仍不可稳定辨认。[匿名复核与对照](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-recheck/pace-review)
