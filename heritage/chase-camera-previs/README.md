# 海岸弯道车队与相机预演

给定车队规模和机位，生成 6 秒的道路坐标、逐车轨迹、镜头与可见性证据。低机位覆盖三辆主车，高机位支持 3–20 辆。高机位切换规模时按车辆编号增加后车，前三辆的路线和时点保持一致。主车在第 72 帧与红车追平，随后领先 4 米。

[播放低机位预演](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-14-curve-previs/outputs/chase.mp4) · [播放 20 车高机位预演](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-14-curve-scale/outputs/high-20.mp4) · [查看原始工具](https://github.com/AAAAyano206/epic-scene-replication/tree/main/skills/curve-previs)

## 离线排程

使用 Python 3.11 与 NumPy。向标准输出写入 JSON，帧号从零开始，距离为米，偏航角为弧度，焦距为毫米。输出逐帧列出相机眼点与目标、车辆编号、道路弧长、车道偏移、世界坐标和车身包围框分离量。

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python plan.py --wide --count 20 > convoy.json
```

`layout.py` 从中心线的累计弧长反求坐标，通过分段三次 Hermite 插值设定前后差。低机位为 4.2 米、32.5 毫米，高机位为 22.5 米、24.8 毫米。路面上逐对作有向包围框分离轴检查。轨迹只使用平面运动学，适合核对排程、取景和接地。

## 本地三维预演

使用 Python 3.11、Blender 4.5.3 Python 模块、ModernGL、支持离屏 OpenGL 的驱动，以及带有 `libx264` 的 FFmpeg。Blender 烘焙相机、车体与滚动轮组，写出可编辑工程和供 ModernGL 使用的网格及矩阵。渲染输出是 1344 × 768、24 帧/秒的彩色、深度、实例编号及边缘图。深度以厘米写入 16 位 PNG，背景编号为 0。

```sh
python -m pip install -r requirements-render.txt
python build.py work/chase
python render.py work/chase chase
python pack.py work/chase chase
python verify.py work/chase chase

python build.py work/aerial --wide
python render.py work/aerial high-20 --wide --count 20
python pack.py work/aerial high-20
python verify.py work/aerial high-20 --wide
```

使用新的工作目录可保留既有结果。`pack.py` 检查全部帧的可见像素、实例深度和屏幕边界，编码无声 MP4 并输出摘要。`verify.py` 从已有产物复核几何、位图和哈希。高机位样片名以 `high-` 开始，供打包器定位正确烘焙结果。

## 历史结果

| 对照 | 实测 | 局限 |
| --- | --- | --- |
| 三车预演 | 144 帧，432/432 个实例有像素；最小车体间隔 1.374 米，黑车最小左边距 183 像素。相同网格与矩阵在原环境复跑，四类位图分组哈希和 MP4 哈希一致 | 无悬挂、侧滑、轮胎变形或碰撞响应。预演使用简化造型 |
| 3、5、10、20 车高机位 | 四档的逐帧实例图保留全部编号，最小屏幕边距 43 像素。生成的 20 车片在五个选定时刻可逐排数到 20 辆，四档分别估计在第 31、31、31、25 帧追平，目标是第 72 帧 | 四档时序均失败。通用检测器在 20 车源片上只匹配 170/2880 个框，固定图块匹配 1374/2880，不能用漏检判定丢车 |
| 首尾帧与整段视频参考 | 整段参考把追平估计偏差从 45 帧减至 11 帧，同时黑车左边缘预警由 0 增至 56 帧，同刻框匹配从 393/432 降为 225/432 | 两种生成流程的权重、输入和采样存在差异。时序与构图未同时通过 |

[三车预演记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-curve-previs) · [规模实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-curve-scale) · [参考方式对照](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-curve-reference)

`evidence/` 收录两组原始动画日志和当时的可见性检查。**本次离线通过 6 项测试**，逐帧复算相机与三车、20 车的全部轨迹，并用既有低机位成片及通道数据核验 **432 个实例观测**、深度和哈希。三维命令沿用上游工具，本次复核以已有产物为准。

下一步在同一车队中只改一辆车的动作时点，分别验相机稳定和其余车辆轨迹，再换道路与夜景。**跨模板待验证。**

[P1 R113 · rig](r113/)

[P2.4 · 平行移动相机与快门](p2-4/)

[P3.2 · 转向与回正](p3-2/)

[P4.1 · 双车身份与轮组](p4-1/)

[P6.1 摄影机冲击响应](p6-1/)

[P7 · 单镜双车与追随摄影](p7-inversion/)
