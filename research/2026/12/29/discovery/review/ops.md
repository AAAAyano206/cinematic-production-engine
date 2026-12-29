# 跨子系统响应面 · 复现与相对路径核验

**上轮两份封存及共同物理依赖完整匹配。新轮悬架、轮胎和碰撞台架只需主仓 Python／NumPy。Cushion 顶框通道仍依赖同级动力学仓及旧主仓目录布局。** 本次仅核对本地代码、Git 对象、散列及已有输出。未执行物理或打开新留出。

## 四仓与上轮封存

| 本地仓 | 只读核验结果 |
| --- | --- |
| 主仓 `04b10d64ddaf77c22ae6946eedaa8bcafebf5eb4` | `research/2026-12-29-method/seal.json` 本身与 `63bce035` 完全相同，**70/70** 项同时匹配清单、封存提交及本机。第二封存 `retry/seal.json` 与 `e6e85047` 完全相同，合计 **101/101** 项匹配，含 70 项基础和 31 项续轮文件。 |
| 制作引擎 `cf152ce59b0d27c23f6ab573bcb03ddc2e69b7e3` | `research/2026/12/29/method/` 与主仓实验树均有 200 个文件，**199/200** 逐字节一致。唯一差异为专项仓自己的入口 README。 |
| 评价仓 `30c31424a1bc141be16aad68a88a15f26a2b17ab` | 相同镜像目录 **199/200** 逐字节一致，差异也只有入口 README。两个专项仓均为透明的结果镜像，保持主仓目录层级才能调用旧物理路径。 |
| 车辆动力学 `1c71a5358d0f5a44f35d5fb4b0ddbaef26cc1350` | 同级仓是顶框 oracle 真实源码依赖。两份封存各自的 **11/11** 环境输入散列匹配，含 7 个动力学 Python 模块、oracle、C++ 内核、Cushion 设置和扫描支撑点。Python 3.15.2、NumPy 2.5.5、平台和完整 C++ 版本字符串与封存相同。三专项仓均为干净工作树。 |

从上轮两份公开回放分别核对了 256 个 `live2` 与 `cut2` 的逐题提案、响应。合计 **512/512** 完全相同。该结果继续用作历史反例，第三个预留承诺保持未开启。 [第三次准入复核](../../research/2026-12-29-method/retry/compiler/guard/loop/review.md) · [上轮首次封存](../../research/2026-12-29-method/seal.json) · [第二次封存](../../research/2026-12-29-method/retry/seal.json)

## 本轮命令和目录约定

以主仓根为当前目录。`D=research/2026-12-29-discovery`，`Z=.runtime/discovery`。以下为接手使用的指令与路径说明，本次未执行。

| 操作 | 需要保留的路径和条件 |
| --- | --- |
| **读公开开发样本** | `D/results/source.json` 已存在，SHA-256 `adfe257056f0dfb06e2a768e262e52bc5a0cb0ef517102cb5d0c8d0d9fb6ed43`。8 个开发任务记录只含 `suspension`／`tire`，每条有 24 初始标签、192 候选标签和四格各 64 个开发评价值。合计 3,776 个样本响应是资料生成账。每臂只可消费 48 个训练标签的承诺仍需用逐点调用日志证明，不能把预计算的完整池直接供选题、排序或拟合。 |
| **在授权后重建开发样本** | 主仓根运行 `OPENBLAS_NUM_THREADS=1 python3 -B "$D/code/collect.py"`。脚本同目录导入 `design.py` 与 `forward.py`，并以脚本所在目录为根独占创建 `D/results/source.json`。当前正式文件已存在，应使用保持相对层级的独立副本以保留现证据。后续回归和区间计算还需 `D/code/baselines.py` 与 `D/code/intervals.py`，目前这些数值模块只依赖 NumPy。 |
| **新子系统碰撞／旧顶框迁移的独立评分** | `design.simulate("impact", ...)` 调用同目录 `forward.py`。`design.simulate("roof", ...)` 解析 `D/../2026-12-29-method/code/oracle.py`。该文件再读取 `research/2026-12-29-coupled/{code/layer128.cpp,cushion/solve.json,scan.json}` 及主仓同级 `../cinematic-vehicle-dynamics/cinematic_vehicle_dynamics/`。需可调用 C++17 编译器。独立评分进程设 `TMPDIR="$PWD/$Z"` 即可把 oracle 的临时编译放在本轮目录，不要把方法镜像的年／月／日层级当作可执行主仓。 |
| **复核清单和终态** | 当前 `D/commit.sha256` 与 `Z/commit.sha256` 字节一致。本次只比较承诺文件。开盲前锁定评测脚本、目标转换（顶框 `9+18c` kN）、任务及测点身份、四格顺序 `normal, clock, material, both`、候选池和预算、终态程序及所有对照、拟合与物理依赖的散列。两批数据和方法结果应写在 `D/results/`，独立判定和运行入口在 `D/review/`。 |

旧方法复核的入口是主仓的 `research/2026-12-29-method/retry/compiler/guard/loop/verify.py`，它需要保留该目录与上级的公开开发数据及解释器。此前的 `transfer.py` 对缓存未命中的观察会运行真实物理，不能用作发版只读检查。当前七个 oracle 依赖已有事前封存记录。D 新运行的代码、用到的 NumPy 随机和线性代数环境、评测程序与精确输入指纹仍须由本轮封存覆盖。
