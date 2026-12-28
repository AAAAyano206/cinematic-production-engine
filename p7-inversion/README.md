# P7 · 单镜双车与追随摄影

[原速、慢放与各轮失败对照](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-inversion) · [运行依赖、输入与复跑顺序](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-inversion/engine) · [终版量测](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-28-inversion/refine/settled.json)

保留 P6 首次侧击的受力反馈与旧伤，比较转向避让、右侧斜面、四点车顶和地面摩擦。初始几何重叠、左右命名错误和步长敏感均计入失败记录。60–63 号才使用更新后的四组细步长，翻滚、滑距与受力代理可复验。仅验证同一四秒实验，未获实车标定和电影级视觉验收。

本目录为专项代码与数据摘录，需要按主仓目录和对应上游输入复跑。不要将 31–46 号的早期列标签直接用于火星定位。跨模板待验证。

## 首次侧击的轮廓返工

[lens.py](engine/lens.py) 在同一套动力学上单独改变摄影机、车身外推范围及两者的组合。主镜采用 line，F130 的尾部灰面消失。首撞处仍被车身挡住。见[四格慢放](https://raw.githubusercontent.com/AAAAyano206/epic-scene-replication/main/research/2026-12-28-inversion/p7-6c/seam-slow.mp4)和[480 帧状态核对](https://github.com/AAAAyano206/epic-scene-replication/blob/main/research/2026-12-28-inversion/engine/continuity.py)。
