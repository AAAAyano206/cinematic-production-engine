# P3.2 · 转向与回正

[主仓四秒原速、五倍慢放和逐帧数据](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-vector/p3-2) · [运行环境与完整工程](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-vector)

此处归档本专项对应的程序、解码实测和六个时刻。复现请在主仓对应位置使用同版脚本与机坪资产。此案例只验证单车在同侧机位的运动，未测跨车型与跨场地迁移。

![四秒时序](strip.jpg)

另附[前轮长焦](lens.py)与[同步四屏](quad.sh)程序。在主仓的 engine 中复现，四个输入分别用 wing、pace、hero 和 detail 的原速影片。
