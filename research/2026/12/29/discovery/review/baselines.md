# 响应面独立基线 · 等观测预算

[实现](../code/baselines.py)仅依赖 NumPy，输入三列为刚度倍率、阻尼倍率、归一化激励。前两列以 1.0 为中心、0.32 为半宽，激励以 0.5 为中心和半宽，标签与输出均为毫米。固定变换不用全体样本估计均值与方差；有限的域外输入保持其坐标值。

| 接口 | 固定算法 |
| --- | --- |
| `predict(x, y, query)` | 三变量完整二次多项式，包含一次项、平方项和两两交互，共 10 列。固定岭惩罚 10⁻⁴，截距不惩罚。输出长度为 `len(query)`。 |
| `strong(x, y, query)` | 普通克里金（Ordinary Kriging），Matérn-5/2 核加权重 0.15 的二次多项式协方差，固定对角正则 10⁻⁵。三个长度尺度乘两种轴向比例共六种设置，只在已观测训练标签中以留一绝对误差选择。少于四个标签或标签全同时使用预定配置。 |
| `acquire(x, y, pool, count)` | 用同一协方差，逐点选择当前后验方差最大的池内位置。每选一点便按其坐标更新方差，批内无需先取得该点标签。数值并列取较早的原池行，优先选择已观测和本批选点以外的位置；独立坐标不足时仍按要求返回不重复的行下标。 |

预测至少需一个观测，冷启动采样可传 `np.empty((0, 3))` 和 `np.empty(0)`，此时用固定先验方差。主动组每轮只以当时获得的标签调用采样和拟合；测量由外层统一负责。比较时保持相同的初始观测、候选池和新增观测个数，在同一留出上评分。重复行回退如被调用，也计入测量预算。固定二次回归可在主动组所获得的同一批标签上重拟合，以单独核对选点与回归器的贡献。

## 本机合成验证

Python 3、NumPy 2.5.5。种子 7019，64 个训练点、50 个独立查询点。二次真值上固定回归最大误差 **0.000092 mm**；另一条含正弦和交互项的合成曲面上，两种回归的平均绝对误差分别为 **1.295 mm** 和 **0.244 mm**。这组结果用于检查接口和基线行为。另通过重复运行、批次去重、冷启动、单标签、空查询、非有限值拒绝、输入不变和显式逐个重新拟合的留一误差核对。未读取新题。

```sh
PYTHONPATH=research/2026-12-29-discovery/code PYTHONDONTWRITEBYTECODE=1 python3 - <<'PY'
import numpy as np
from baselines import predict, strong, acquire

rng = np.random.default_rng(7019)
low, high = [.68, .68, 0.], [1.32, 1.32, 1.]
x = rng.uniform(low, high, (64, 3))
query = rng.uniform(low, high, (50, 3))

def quadratic(points):
    a, b, e = points.T
    return 18 + 4*a - 3*b + 9*e + 2*a*b + 8*e**2

def curved(points):
    a, b, e = points.T
    return 15 + 4*a - 3*b + 5*np.sin(5*e) + 3*np.sin(7*(a-1))*np.cos(5*(b-1))

assert np.max(abs(predict(x, quadratic(x), query)-quadratic(query))) < 1e-3
fixed, flexible = [
    np.mean(abs(model(x, curved(x), query)-curved(query)))
    for model in (predict, strong)
]
pool = np.vstack([x[3], query[7], query[7], query[4]])
indices = acquire(x, curved(x), pool, 2)
assert set(indices) in ({1, 3}, {2, 3})
np.testing.assert_array_equal(indices, acquire(x, curved(x), pool, 2))
print("fixed and strong MAE in mm", fixed, flexible)
PY
```
