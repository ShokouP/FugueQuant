# 在已有 FQ 归档里保护指定观测量

[English](REFINE.md) · [离线示例](../examples/refine_archive.py) · [标准文件布局](FORMAT.md) · [渐进数组与读回约束](ADVANCED.zh-CN.md)

对测光、积分和矩等任务，像素或格点的平方误差只能回答部分问题。`fuguequant.refine` 让应用决定优化目标、检查方法和准许改动的位置。它面向已有的本地 `.fq` 文件，修订后仍按原目录、原包长和原有 Reader 读取。

完整费用包括目录、原样张量、所有物理包和尾部空位。新文件与原文件等长。评分函数、梯度、目标和报告均留在编码端。若实际使用需要坐标文件、掩码等附加件，必须另行计费。按具体观测量改动文件属于**离线定向校准**。普通 `pack`、`dumps` 的默认路径保持原样。误差改善不代表求解提速。

## 先跑通一个例子

用包含该模块的本地源码或安装包。Python 3.10 及以上，NumPy 1.26 及以上。以下命令在源码根目录运行，`demo` 应尚不存在。

```sh
python -m pip install .
python examples/refine_archive.py --directory demo
python -m fuguequant.edit inspect demo/base.fq demo/packets.json
python -m fuguequant.edit fit demo/base.fq demo/packets.json demo/goals.npz demo/fit.fq
python -m fuguequant.edit audit demo/base.fq demo/packets.json demo/fit.fq
python -m fuguequant.edit scan demo/fit.fq demo/packets.json demo/goals.npz demo/scan.fq --max-words 32
python -m fuguequant.edit audit demo/fit.fq demo/packets.json demo/scan.fq --policy words
```

示例生成一张二维场和一个保持原样的整数张量，选中三包。可对照 `unconstrained.fq` 和 `accepted.fq`，观察质量守恒的容差如何拦下一个能降低损失的更新。省略 `--directory` 时只用临时文件。CLI 及示例拒绝覆盖已有输出。

| 命令 | 用法 |
|---|---|
| `inspect` | 给出源摘要、包档位、当前增益和偏移。`start` 是张量中的标量位置，`pos` 是选区向量中的标量位置，`offset` 和 `gain_offset` 是文件内字节偏移。 |
| `gains` | 第三个文件为只带 `gains` 的数值 NPZ，每个选中包给一个非负增益。此命令按 FP16 舍入直接设置，不作质量判断。示例生成的 `gains.npz` 是原增益。 |
| `fit` | 联合拟合所选包的增益，码字不变。 |
| `scan` | 只搜索短码，增益不变。`--max-words` 限访问次数，`--seconds` 是每次访问之间检查的软时限。 |
| `audit` | 默认只许改增益。`--policy words` 只许改短码，`--policy both` 两者皆可。 |

选区文件例如 `{"field":[1,2,3]}`，张量名对应从零起算的物理包编号，写 `null` 选整个张量。先按映射顺序，再按编号列表顺序拼接。`fit` 和 `scan` 的 NPZ 必须有一维 `target`，还可给非负 `weights`、形状为 `(r,n)` 的 `projections`、形状为 `(r,)` 的 `totals`。只用可信的数值文件。读取时禁止反序列化 Python 对象。若整轮被拒绝，输出为输入的逐字节副本，原因在 `round`。所有命令可用 `--sha256` 指明可信源摘要。`audit` 另接受 `--output-sha256`。

## 固定码字，只改指定包的增益

```python
import numpy as np
from fuguequant import refine as rf

mask = {"field": [1, 2, 3]}
v = rf.select("demo/base.fq", mask)
print(v.gains, v.count, v.source_sha256)
with np.load("demo/goals.npz", allow_pickle=False) as data:
    loss = rf.Quadratic(**dict(data))
fit = rf.refit_gains(v, loss, passes=16)
print(fit.before, fit.trial, fit.after, fit.reason)
receipt = fit.selection.write("fit-only.fq", gains_only=True)
assert rf.verify_changes("demo/base.fq", "fit-only.fq", mask) == receipt
```

可以跨张量、跨档选包。`v.take(mapping)` 从完整形状数组中按选区顺序提取数据。BF16 位串须先用 `fuguequant.bf16_float` 展开，整数数组直接按数值解释。`v.scatter(decoded_mapping, y)` 复制相关数组到 FP64，再替换选中位置。选区外应当填原文件读回值。候选按标准 FP32 结果提升至 FP64 评分。下游若另有精度转换、正交混合或物理单位换算，应在评价时一并还原。

设 n 个可动位置的目标为 x，读回为 y。`Quadratic` 的损失是

```text
Σᵢ wᵢ (yᵢ−xᵢ)² + ‖P y−b‖²。
```

默认 `b=P x`。若测量覆盖全场，先从完整目标里扣除固定部分的**原读回贡献**，例如 `b=P选区 y旧选区 + P全场(x全场−y旧全场)`。一条投影的罚系数为 α 时，将该行及对应的 b 同乘 √α。可令 `weights=0` 只保护投影，解可能不唯一。

固定码字后，令 z 为单位增益解码，每包的 z 在其他位置补零成为 G 的一列。各列支撑不交，正规方程系数为 `diag(Σ w z²) + (P G)ᵀ(P G)`。实现只存对角、右端和 r×p 的小矩阵，p 为包数。每步解一个有上下界的单变量问题，并同步更新跨包残差。时间量级为 `O(n(r+1) + passes·p(r+1))`。有限次迭代给出候选，FP16 落盘值的最终效果须重新解码检查。无全局最优保证。

`v.with_gains(g)` 直接构造提议，`rf.try_gains(v, g, objective, guard=...)` 可对外部求解器交来的同一组增益作联合检查。允许范围为 0 到 65,504。`v.decode(unit_gain=True)` 把包增益替换为 1 后再解码，原增益是零也能取得方向。选中 F16 张量若无法有限读回会被拒绝。

## 批量生成合法邻码

```python
m = v.neighbors(0, 0)
print(m.gain, m.codes.shape, m.positions, m.delta.shape)
y = v.decode()
for batch in v.neighbor_batches(batch_words=8):
    for move in batch:
        scores = loss.scores(y, move)
        assert scores[0] == 0
```

`neighbors` 的第一个参数是选区里的包序号。d16、d32 的第零项保留原码 h，之后按坐标顺序减一、加一。若带符号连分行列式系数为 r，邻码为 `(h ± r_j) mod q`，全程使用整数。每个索引为 16 个小端字节，一个批次只含一种 d。`move.codes` 形状是 `(1+2d,16)`，`move.code(k)` 返回实际字节。`values` 与 `delta` 分别是读回和相对第零项的差量。`move.positions` 指向选区向量，已计入内部带符号逆 Walsh 变换。

d16 的两枚码字共享 32 个物理位置。即使尾部只余一个有效位置，配对码字仍然可能改变它。依次接受更新时须刷新同一窗口的候选。也可用 `rf.try_moves(v, [(0,0,2),(0,1,1)], objective)` 一次尝试多个选择，按选区包号、包内码号、候选序号给出，以整组真实读回为准。相交窗口的舍入误差不能通过简单相加恢复。

底层接口 `rf.lift_neighbors(words,d)` 只收 1 至 4,096 个不带增益的原始码字。`rf.decode_packets(payload,d,unit_gain=True)` 与 `rf.neighbor_batches(payload,d,visible=n)` 接受完整包，n 是缓冲区的可见总长度。此时位置相对于缓冲区起点。d64、d128 只支持改增益，原样张量没有包增益。

## 让应用决定整轮是否保留

```python
def objective(y):
    return loss(y) + 0.01 * float((y @ y - target_mass)**2)

def score(current, move):
    return loss.scores(current, move)

def guard(old, new):
    return abs(new @ new - target_mass) <= abs(old @ old - target_mass)

target_mass = float(loss.target @ loss.target)
step = rf.sweep(fit.selection, objective, score=score, guard=guard,
                order="both", max_words=64)
decision = rf.assess(v, step.selection, objective, guard=guard)
decision.selection.write("joint.fq")
```

`score` 接收当前选区的只读视图和一组候选，为每个候选返回一个有限分数，取最小值。同分保留原码。若要留存某一步向量，请主动复制。省略评分函数时，内置二次型使用带全局残差的局部差分，普通目标逐个候选复制全向量求值。若外部逆变换为 A，可用 `move.delta @ A[:,move.positions].T` 得到物理坐标中的差量。非线性目标可只把梯度用于初筛，整轮仍以完整损失为准。

一次正反扫描算一整轮。`max_words` 包含回访次数。软时限到了也要验证已完成部分，复现实验优先规定访问次数。只有终点损失严格下降，才调用可选 `guard` 检查硬约束。回调应可重复且无副作用。异常或非有限分数会中止调用。`assess` 可将多个已被代理接受的阶段合在一起，再按真实目标决定保留或回退。要求原件、选区及顺序相同。`Round.updates` 记录暂时更新次数，文件回执记录相对原件的净差。

## 验证范围

选择时会读遍并验证整个源文件。默认最多选 8,388,608 个可见位置，投影矩阵较大时请缩小选区。`write` 分块复制未选部分，复核原件摘要，只在新路径生成文件。`dumps` 在内存生成整包字节。运行期间须保持原件稳定。接口不自动下载远端归档。

`verify_changes` 逐字节核对许可范围之外的内容，检查选中包的格式并拒绝改动完全不可见的填充码字。它不能证明搜索经过或其他物理量的表现。渐进场暴露的是组件张量。若应用需要残差叠加、分组增益、异常值恢复或读回投影，最终验收时应按应用顺序执行。

运行 `python examples/check_refine.py --source 可信的v0.2源码根目录` 可核对合成算例。`--baseline` 可传本地编译的旧原生库。运行 `python examples/check_sdk.py --sdk 可信的SDK源码根目录` 可独立互读。
