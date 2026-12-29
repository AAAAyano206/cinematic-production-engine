# 车轮旋转与快门积分

[历史实验与对照视频](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-15-breakwater/wheels)中，黑车前轮共 144 帧，轮圈检测覆盖率 100%，轨迹残差中位数 2.5199 像素。按速度估计和 0.36 米半径积分相位，每一帧的半快门曝光采样 12 次。此实现只改局部辐条，不能验证轮胎接地、打滑或悬挂，也不作为后续物理主镜的替代品。

Python 3.11、NumPy、OpenCV 4.11。运行 `python3 verify.py` 检查相位差、整周周期和曝光积分。复核通过，合成覆盖图标准差从 0.200 降到 0.129。未重新出片。有对应源片和 FFmpeg 时可执行 `python3 repair.py interlock.mp4 out.mp4 --report run.json --sheet panel.jpg`。脚本使用原镜头的轮心搜索窗、帧数和速度曲线，不能直接用于任意车辆。

下一步用独立轮速与地面运动估计验证相位，并把曝光放回原生渲染过程。

[P2.1 · 滚动相位与逐帧角度读取](p2-1/)

[P3.4 · 高速直行](p3-4/)
