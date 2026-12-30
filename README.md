# 电影制作引擎

[研究方法内循环 · 物理反证](research/2026/12/30/kernel/)　十二卡闭环搜索产生69个部署方程，第三代9个种子改变物理行为，均有逐题退步

[闭环误差驱动提案 · 独立否决](research/2026/12/30/frontier/)　凌晨14项实验、67条执行记录，双通道切断复现全部432次决策，未达L4

[干预与测点分离 · 独立否决](research/2026/12/30/aliasing/)　首轮旧投影归因已复核，双版修正仍未通过，拒绝推进

[稀疏观测与历史否决 · 复核归档](research/2026/12/30/abstain/)　同步独立复核补充稿，保持原登记摘要与四仓证据一致

[步幅迁移纠偏 · 独立否决](research/2026/12/30/truststep/)　独立复核三代同轨，保留无历史强对照，拒绝晋级

[峰值记忆迁移 · 复核补充](research/2026/12/30/retention/)　补存独立审查澄清稿，保持原判决与证据摘要

[自选反证干预 · 继承否决](research/2026/12/30/interrogate/)　短式返工128条改善，清空同样接近数值精度，未证明继承优势

[承力切换递推 · 独立否决](research/2026/12/30/switching/)　双脉冲验证承力记忆，补核14份轨迹未超阈值，继承门禁仍失败

[接触记忆辨识 · 独立否决](research/2026/12/30/recall/)　多次离面递推每档496对受控差分通过，闭环仍有53题退步，拒绝晋级

[正交状态干预 · 独立否决](research/2026/12/30/tangent/)　离面局部辨识改善，分层正交臂仍有79题退步，下一步区分接触记忆

[响应差约束 · 独立否决](research/2026/12/30/contrast/)　历史改变第二代方程，相对切断29题纯获益、99题退步，保留原基线

[离面方程辨识 · 独立否决](research/2026/12/30/flight/)　两条旧反例速度改善，仍有70题退步，18次方程选择与切断一致

[事件分支辨识 · 独立否决](research/2026/12/30/branching/)　连续通过0/32，固定响应安全上界仅2格，转向离面动力学辨识

[干预收益辨识 · 独立否决](research/2026/12/30/separate/)　跨机制误收84条，主动校准仍有2条末速反向，未通过连续收益门槛

[首越界研究 · 独立否决](research/2026/12/30/onset/)　卸载力越界消除，原查询零退步但零严格收益，切断和清空均复现部署

[反例搜索 · 独立否决](research/2026/12/29/counter/)　局部改写在7200个开发探测点仍有1条限幅，末代退步且未胜切断，保留原基线

[竞争机制 · 独立否决](research/2026/12/29/rival/)　首代离面发散，末代相对冻结和随机严胜均为零；保留反例，不晋级

[逐次测量 · 独立否决](research/2026/12/29/adapt/)　35臂复核一致，34/48次力响应未转化为严格事件收益，保留六项对照

[主动干预 · 独立否决](research/2026/12/29/probe/)　新系统三代严格通过0、1、0格。逐次学习在已开题诊断中取得29/48次力响应，未获晋级

[事件机制 · 三组独立否决](research/2026/12/29/events/)　三组新机制均未获连续继承优势，实测跨系统退步和逐格选优上限，冻结三路，L4未通过

[多物理观测 · 独立判决](research/2026/12/29/sensing/)　四次独立验证未通过，保留原基准，公布压溃盒反例、回放和方法上限

[自主实验设计 · 逐格否决](research/2026/12/29/discovery/)　19 臂独立盲测 0/16。改进筛选后共同起步 64/64，后两轮仅 36/64、22/64。保留亲代，第二套题保持封存。L4 未通过。

[方法改写实验 · 自动改写复核](research/2026/12/29/method/)　自动循环能够修改提案方法并回退，切断构造器继承后 512 道题的最终提案完全相同。L4 未过，第三次盲测未开启。

[四秒顶框标定的程序继承](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-recursion)　第四代 25/32 题误差在 1 mm 内，固定回归 29/32。递归改进未获支持，P1 不放行。 [专项复核](research/2026/12/29/recursion/) 从训练误差生成修正项，写盘后由下一代加载。第三代因最差题恶化被拒，第四代退回第二代重开。清空系数后仅移植候选库，未见连续收益。

**规划单镜头和映射帧时钟。** [五引擎四秒预演与实跑记录](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts) · [宽机位画面](https://github.com/AAAAyano206/epic-scene-replication/blob/main/contracts/evidence/wide/preview.mp4)

## 架构

```mermaid
flowchart LR
    A["提示词"] --> B["四秒模板"] --> C["镜头和时间映射"] --> D["摄影机与声音标记"]
```

## 安装与快速开始

Python 3.10+、NumPy。带画面导出的跨仓预演需要 FFmpeg。

```bash
python -m pip install ".[test]"
cpe examples/input.json --out output
python -m pytest -q
python examples/reproduce.py --out output
```

读取包含提示词与景别的 JSON，输出 ProjectSpec、StorySpec、ShotSpec。加入 120 Hz SceneState 序列可输出与影片同钟的 CameraState。 [输入示例](examples/input.json) · [实际输出示例](examples/output.json)

## Python SDK

`plan(prompt, framing)`、`camera_states(project, shot, states)`、`conform_audio_events(project, shot, events)`。 输入输出字段及坐标轴遵循[主仓协议](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。命令执行失败时返回退出码 2，评价结果中的 fail 是实验结论，仍会写出报告。

## 技术边界

支持指定含「翻滚」「翻覆」或 rollover 的四秒模板。输出镜头规划、局部跟拍与时间标记。任意脚本生成、镜头调度、导演模型、视听混合及跨镜延续待接入。快门记录用于协议，当前预演没有曝光内积分。

## 来源与研究迁移

复用精确分数时间轴与声音对齐算法，摄影机世界至 OpenCV 变换由当前 SDK 构建。 历史由项目归档入口管理。 [可追溯来源](docs/sources.md) · [许可证状态](LICENSE)

## 同工程仓库

[项目主仓](https://github.com/AAAAyano206/epic-scene-replication) · [车辆动力学](https://github.com/AAAAyano206/cinematic-vehicle-dynamics) · [神经渲染](https://github.com/AAAAyano206/cinematic-neural-rendering) · [制作](https://github.com/AAAAyano206/cinematic-production-engine) · [世界模型](https://github.com/AAAAyano206/cinematic-world-model) · [评价](https://github.com/AAAAyano206/cinematic-evaluation)

## 研究交接 · 2026-12-29
[日报](research/2026/12/29) · [知识库](knowledge) · [接力计划](roadmap) · [验收基准](baselines) · [同刻视频、慢放与消融](https://github.com/AAAAyano206/epic-scene-replication/tree/main/research/2026-12-29-refit/shot)

CPU 演示从受限中文输入规划预演，真实镜头使用单独编写的连续摄影机。构图通过只覆盖规则内样例，双车挤压位置被挡。 [五引擎集成验证](https://github.com/AAAAyano206/epic-scene-replication/tree/main/contracts)。下图来自主仓实跑的对照镜头，独立 CPU 示例的能力见上文。

![四秒抽帧](research/2026/12/29/eight.jpg)

### 保留原提交的研究来源

- [shot-reference-analysis](heritage/shot-reference-analysis) · a4299bf16822e67b3e18eaff1e4e4dcb802fc392
- [chase-continuity](heritage/chase-continuity) · a442ea7c78945a1ad29715b470b80cd625f21ce2
- [chase-camera-previs](heritage/chase-camera-previs) · 86dcb6a4a5863470896116f6647887fa3651d522
- [vehicle-framing-audit](heritage/vehicle-framing-audit) · d65d605bd5291e9c5ce87087db3eef794430dbac
- [wheel-shutter-study](heritage/wheel-shutter-study) · 5010465943cf4f8debadae383f1bedfda7bce327
- [cinematic-conform](heritage/cinematic-conform) · 14131b1ae6110e6aced7c424893eceae0deae0a6
- [contact-sound-events](heritage/contact-sound-events) · 58416a5a96578921d086e7840e95369b1329e636

旧脚本按当时环境保存，不随 SDK 执行。原路径和失效引用用[跨仓映射](https://github.com/AAAAyano206/epic-scene-replication/tree/main/docs/refit/migration)查找。原文件许可没有改变。

[epic-scene-replication](https://github.com/AAAAyano206/epic-scene-replication) · [cinematic-evaluation](https://github.com/AAAAyano206/cinematic-evaluation) · [cinematic-neural-rendering](https://github.com/AAAAyano206/cinematic-neural-rendering) · [cinematic-vehicle-dynamics](https://github.com/AAAAyano206/cinematic-vehicle-dynamics) · [cinematic-world-model](https://github.com/AAAAyano206/cinematic-world-model)

### 测试边界
默认 pytest 发现范围是当前发行包的 tests。首次整合的远端流水线误收集了历史实验的同名模块、外部包与独立工作目录测试，未能完成。旧环境按各自的说明在 heritage 子目录复现，不计入 SDK 的通过数。归档的完整性另由主仓逐文件、提交和媒体校验。
