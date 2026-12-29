# 逐帧剪辑与声音同步

把连续源时间映射到放映帧，将主机位和补拍机位编成可复核的标记表，并把有明确发生时刻的音效定位到音频采样点。慢放工具支持逐帧重复、把原始高速曝光改用较低帧率播放，以及等步长抽帧。每种策略都能对已有成片解码复核。

[《港城追逐 · 连锁》原始实验](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-harbor-cascade) · [《双索》主镜与高位五倍慢放](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-21-parallax/outputs/sync.mp4) · [原始剪辑实现](https://github.com/AAAAyano206/epic-scene-replication/tree/main/skills/harbor-cascade)

## 离线复核

时间线和单元测试使用 Python 3.10 及以上的标准库。视频导出和解码核验另需支持 `-fps_mode` 的 FFmpeg、FFprobe，导出需 `libx264`。

```sh
python3 -m unittest discover -s tests -v
python3 conform.py evidence/harbor-cuts.json \
  --fps 24 \
  --receipts evidence/harbor-camera-receipts.json \
  --cues evidence/harbor-cues.json \
  --clip-cues evidence/harbor-audio-alignment.json
```

`conform.py` 输出 480 帧的源时间、23 个相机标记、62 条声音提示和 27 段声音定位数据。物理源时间允许为负。剪辑区间采用左闭右开，首帧为 0，首个 Blender 帧为 1。每段的两端由 `start`、`end_exclusive`、`physics_in`、`physics_out` 指定，相邻段必须在帧和物理时间上衔接。

机位按已选相机回执及原始镜头槽生成。两个相机槽可以保留同一个画面标签，标记中带快门和实际相机名。带 `physics_s` 的声音提示使用同一映射换算放映时刻，人工指定的提示使用 `time`。以 48 kHz 为默认采样率，按最接近的采样点取整。对于有起音位置的声音片段，起点为 `transient - ref / speed`，其中 `ref` 相对于片段的 `source_offset`。结果可送入音频编辑器定位，负起点表示声音片段从时间线开头前开始。

## 制作和核验慢放

```sh
# 24 帧/秒的输入，每张画面重复四次
python3 replay.py export source-24.mp4 slow4x.mp4 --fps 24 --hold 4
python3 replay.py audit source-24.mp4 slow4x.mp4 \
  --source-fps 24 --replay-fps 24 --hold 4

# 120 帧/秒母片保留每个原生曝光，以 24 帧/秒播放
python3 replay.py export master-120.mp4 slow5x.mp4 --fps 24
python3 replay.py audit master-120.mp4 slow5x.mp4 \
  --source-fps 120 --replay-fps 24
```

用 `--stride 5` 可取母片第 0、5、10 帧及后续同一步长的帧，得到 24 帧/秒的原速预览。导出接受偶数宽高的 8 位 YUV 4:2:0 本地视频，生成无声、无插帧的 H.264 MP4。核验检查两路各自的时间戳网格和解码帧哈希序列。导出实现处理像素和时序，画面旋转与色彩元数据需要在发行流程复核。

## 历史实测与失败

| 案例 | 结果 |
| --- | --- |
| 《连锁》剪辑工程 | 480 帧、20 秒，重开工程后 480 帧的相机数值与入选机位最大差异为 0，30 对干预对照的相机最大差异为 0。原始工程有 23 个标记，发布画面可见 22 镜。首版补拍相机的光学数据残留弱引用，复制到本地数据块后复查外部依赖为空 |
| 去车半速对照 | 两路分别取第 393–421 帧逐帧以 12 帧/秒放映，再将第 460 帧保留 19 个输出帧，合计 48 帧、4 秒。末尾的重复画面是有意定格 |
| 声音初混与终混 | 初混反复从同一位置开始引擎采样，片头和尾声可听出重复。终混改用 9 个不同起点与速度，历史成片测得综合响度 −15.6 LUFS、真峰值 −1.5 dBTP |
| 《双索》原生曝光 | 120 Hz 母片的 690 个不同曝光以 24 帧/秒放到 28.75 秒，逐帧解码一致；正片选用了其中 138 帧。现有并排片两路按 0–689 帧对齐，回解后的低分辨率分区最大平均像素误差约 2.00 和 2.20 |

[《连锁》历史半速对照](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-14-harbor-cascade/outputs/control.mp4) · [《双索》时间线及解码记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-21-parallax) · [已有五倍慢放](https://media.githubusercontent.com/media/AAAAyano206/epic-scene-replication/main/research/2026-12-21-parallax/outputs/h3-slow.mp4)

发布目录包含时间戳、相机回执、混音定位参数和历史解码摘要。**本次离线通过 10 项测试**，24 个物理接触提示复算与历史时码之差不超过 5 微秒。另对已有的 120 帧/秒母片和 24 帧/秒慢放成片执行只读审计，**690/690 帧的解码哈希相同**。本次新导出命令只验证了内存帧序列与参数，编码出口待实际导出时复验。

下一步用独立场景复验可变帧率来源、多轨声音起音和外部剪辑软件往返。历史像素和时间戳结果适用于所列输入，写实观感仍需审片。**跨模板待验证。**
