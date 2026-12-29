# 追车构图与出画风险

三辆车进入同一镜头时，逐帧检查前景大车中最左一辆。记录未检出、预测越界、距边界不超过 12 像素和安全检测。漏检不能直接记作出画。该代理偶尔会选到别的车，不具备长期身份跟踪能力。

运行 `python3 verify.py` 即可用标准库重放七条冻结检测记录。复核通过。原版 144 帧中有 87 帧靠边、7 帧预测越界，正面拉开机位的选片两项均为零。原始阈值针对 1344 × 768，换尺寸需要重新标定。下一步逐帧标注身份与遮挡，验证左车角色变化时的误报率。

要测自有片段，安装 NumPy 与带 DNN 的 OpenCV，准备兼容的 OpenCV Zoo YOLOX-S INT8 权重。运行 `python3 check_visibility.py input.mp4 report.json --model yolox.onnx`。历史报告含权重散列与参数。未附权重和媒体，本次没有重做推理。

[主仓七条构图实验和原片对照](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-14-vehicle-framing)
