# 在压缩权重上做矩阵乘法，按预算保存科学数组

[English](ADVANCED.md) · [文件格式](FORMAT.md) · [离线示例](../examples/advanced.py)

以下接口随 v0.3.0 发布。安装本目录的源码或由它构建的 wheel。已有的 v0.2 文件可直接读，无须重压。演示只依赖 NumPy，使用临时目录，不需要网络或显卡。

```powershell
python -m pip install .
python examples/advanced.py
```

如需与 SDK 互认文件，请按[双向互读步骤](VERIFY.md#exchange-archives-with-the-sdk)准备单独的 SDK 源码目录。运行 `python examples/check_sdk.py --sdk ../fq-sdk`。程序分两个解释器读写生成的测试数组，比较两种格式、八个普通归档的完整字节，检查可选搜索和多层数组各组件。两个分支的 Python 接口各自独立。

可加 `--library ./fq_cpu.dll` 验证本分支的 AVX2 后端。若已编译独立的 SDK C++ 库，再加 `--sdk-abi 路径`，检查四档非对齐解码和八次点积。两份动态库需要分别构建，只加载可信文件。

## 读一个矩阵，反复乘不同向量

```python
import numpy as np
import fuguequant as fq

rng = np.random.default_rng(4)
w = rng.normal(0, 0.1, (512, 256)).astype("f4")
v = rng.normal(size=256).astype("f4")
buf = fq.dumps({"W": w}, roles={"W": 64})
with fq.Reader(buf) as reader:
    y = reader.matvec("W", v)
    W = reader.bind("W")
print(W.shape, W.nbytes)
np.testing.assert_allclose(W @ v, y, atol=1e-5, rtol=1e-5)
```

一次查询用 `matvec`，它分块读取并检查当前范围。反复查询用 `bind`，它复制并校验所选矩阵的压缩包，关闭原文件之后仍能用。`nbytes` 计入边界共享的包，Python 对象、工作区和结果另占内存。两种方法都支持不同档位混排、行宽不对齐和原样矩阵。对三维专家栈传 `expert=0` 即可取第一个专家。若已持有统一档位的连续包，调用 `fq.bind_packets(data, d, (rows, cols), backend=cpu)`。末尾不足一包也要传完整载荷。

输入是一维实向量，结果为 FP32。请用读回后的矩阵做数值对照。坐标变换、累加顺序和 BLAS 都会影响末位，量化误差另算。

### 使用 AVX2

可选加速库要求小端 x86-64、AVX2、FMA 和 F16C。在本机用可信源码构建，输出文件名要未被占用。Windows 和 Zig 示例为

```powershell
python -m fuguequant.native fq_cpu.dll --cc zig
python examples/advanced.py --library ./fq_cpu.dll
```

Linux 和 Clang 可把文件名换成 `libfq.so`，编译器选项换成 `--cc clang`。读写时显式传入后端。

```python
from fuguequant.native import Native

cpu = Native("./fq_cpu.dll")
with fq.Reader(buf, backend=cpu) as reader:
    fast = reader.bind("W")
np.testing.assert_allclose(fast @ v, y, atol=1e-5, rtol=1e-5)
```

长码编码时只保存回溯分支位，解码用小查找表共享相邻输出的历史位。完整解码把逆 Walsh 和有限性检查接到解包过程。矩阵乘法遇到对齐的编码段时，先把查询向量变换到编码坐标系，再做点积。非对齐的分片边界最多暂存一个解码包。NumPy 路径使用有界分块。旧 ABI 101 动态库仍可读写，矩阵乘法回退到分块路径。`cpu.fused` 可确认新入口是否可用。文件内容不能指定加载哪一个库。

本机在 Intel Core Ultra 9 275HX、Windows、Zig 0.13.0 上对两份动态库做了三轮交错计时，每轮 35 次。以约 839 万个位置的矩阵为例，d=128 和 d=64 点积内核耗时比分别为 2.96 倍和 2.22 倍（旧版耗时除以新版耗时）。d=32 为 0.996 倍，未见稳定加速。见[四档结果、已绑定矩阵的计时和复现命令](VERIFY.md#one-cpu-measurement)。这些数字只覆盖指定 CPU 操作。

### 只读取需要的行

`bind` 和 `matvec` 都接受连续非空行范围 `rows=slice(start, stop)`。命令行对应 `--rows START STOP`，不含结束行。以 [Qwen4 12.70 GB 文件](QWEN4.zh-CN.md) 为例，以下两行共用一个 258 字节的包。读取目录后，绑定只需再读这一包。

```python
name = "model.language_model.layers.0.mlp.experts.down_proj"
with fq.Reader("qwen4-35b-a3b-12.70GB.fq") as reader:
    pair = reader.bind(name, expert=0, rows=slice(0, 2))
assert pair.shape == (2, 512) and pair.nbytes == 258
print(pair @ np.ones(512, dtype="f4"))
```

没有整份模型时也能运行 `python examples/qwen4_preview.py --matvec`。脚本从固定的公开版本请求一段数据，先核对实长和 SHA-256，再对同一个包做两次乘法。离线使用时可用 `--packet first.bin` 指定已保存的同一包，或用 `--local PATH` 指定对应的完整文件。

## 让某些位置更重要

```python
def absolute(target, decoded):
    return np.abs(target - decoded)

priority = np.ones(256)
priority[:16] = 4
new = fq.dumps(
    {"W": w}, roles={"W": 64}, weights={"W": priority},
    metric=absolute, adaptive=True,
)
assert len(new) == len(buf)
```

`pack`、`dumps` 和 `encode_group` 不传新选项时沿用原搜索。对整个归档，`weights` 按张量名指定非负、有限、可广播的权重。单组和科学数组直接传权重数组。默认用平方误差。回调接收两份互相独立的 FP64 数组，形状是 `(包数, 实际位置数)`，输出同形状的非负有限代价。无权重时也可每包返回一个数。末尾不足一包时单独算分，回调看不到补零。建议按每行独立确定代价，避免分块尺寸影响结果。

带自定义目标时，除原编码外再用 0.875 倍和 1.125 倍搜索尺度试编，固定编号时也尝试最小二乘增益。候选必须在真实读回后降低所给代价才会替换。这是有限候选集上的比较，没有全局最优保证。

`adaptive=True` 按每包局部能量额外试一个尺度。每 32 个位置为一块。设有效位置总数为 `n`，第 j 块有效长度为 `n[j]`，其 BF16 输入平方和为 `e[j]`，则

```text
C = n * sum(e[j]^2 / n[j]) / sum(e[j])^2
```

全零包取零。完整 d=64 包有 32 块，公式简化成 `32 * sum(e[j]^2) / sum(e[j])^2`。低于 1.25 时不额外试大尺度。C 在 [1.25, 2)、[2, 4)、[4, ∞) 时，分别把短码首个搜索尺度或长码 gamma 乘以 1.25、1.5、2。开启自适应后，还要求相对于原包，BF16 读回的平方误差严格下降且范数偏差不增。编号和增益可能改变，文件格式、目录与实长不变。`pack` 回执的 `search` 给出参与搜索和实际更换的包数。静态误差改善能否转成任务收益，需要另测。

## 精确保留极值，按需读取残差层

```python
x = rng.uniform(0, 1, size=(71, 71))
x = (x + x.T) / 2
x[0, 0] = 500
opts = dict(layers=(64, 64, 32), outliers=1, group_size=71)
plan = fq.plan_field(x, **opts)
assert plan == fq.plan_field_shape(x.shape, x.dtype, **opts)
limit = plan["prefixes"][1]["bytes"]
data = fq.encode_field(x, **opts, cap=limit)
assert len(data) == limit
with fq.FieldReader(data) as f:
    print(f.verify())
    coarse = f.read(1)
    full = f.read()
    assert coarse[0, 0] == full[0, 0] == 500
    first_file = f.prefix(1)
    y = f.matvec(np.ones(71), layers=2)
```

- `layers` 按顺序列出 1 至 32 层，每层可选 16、32、64、128。首层编码原数组，此后逐层编码前一层剩余的误差。`cap` 和 `field_cap` 同时限制字节数和字段数，取放得下的最长完整前缀。低于首层费用时报错。这里按整层收费，不适用普通逐组升档的 511 B 界。
- `outliers=k` 精确保留绝对值最大的 k 个位置，同值优先保留展平序号小的。也可以传同形状的布尔掩码。这些位置不参与增益拟合，每一层读回时都恢复原值。`group_size` 指定沿 C 顺序相邻多少个位置共享一个额外增益。按行设增益时填写列数。每层都重新计算各组峰值，末组可以不足。省略该项时沿用包内 FP16 增益。
- 支持有限的 FP16、FP32、FP64 以及 BF16，`uint16` 按 BF16 位串解释。残差工作区和最终读回用 FP64，编码层经过 BF16。数值跨度大时建议按组归一化。`pack_field` 只写新文件并给出 SHA-256。`raw_breakdown` 拆分 `split["raw"]` 内的元数据、索引、精确保留值、组增益。它们已经计入全文件字节。
- 若某包增量不能降低残差平方和，或让所选代价升高，该包的增益置零。搜索在原数组单位下评估当前残差，精确保留位置的增量按零处理。自适应的 BF16 附加判据在归一化坐标中检查。全局投影与非线性任务误差应单独核对。编码时会持有完整 FP64 残差、组增益和分块工作区。`FieldReader.matvec` 逐块累加 FP64 结果。
- `f.prefix(k)` 返回可独立读取的较短文件。`f.write_prefix(path, k)` 分块写入新文件。两者都重建目录、原样复用编码包。直接截断旧文件会留下错误偏移。对来源未知的文件应先 `f.verify()`，或在打开时提供可信 `expected_sha256`。

## 显式检查物理条件

```python
rules = [
    fq.physics.bounds(lower=0),
    fq.physics.symmetry(),
    fq.physics.conserve(x.sum()),
]
corrected = fq.decode_field(data, constraints=rules, atol=1e-9, max_iter=128)
print({rule.name: rule.violation(corrected) for rule in rules})
```

应用在读回时提供目标，文件里不存可执行函数。守恒积分可用 `conserve(total, axis=-1, weights=cell_widths)`，积分权需能广播到原形状，目标按其余轴给出。反对称条件用 `symmetry(sign=-1)`。自定义条件同时提供投影函数与独立残差函数。

```python
def zero_wall(a):
    a[:, 0] = 0
    return a

wall = fq.physics.Constraint("wall", zero_wall, lambda a: a[:, 0])
bounded = fq.physics.project(full, [wall, fq.physics.bounds(0, 1)])
```

每轮依次投影，恢复受保护位置，再检查每个条件的最大绝对残差。条件冲突或未在上限内收敛会报错。容差需按物理单位选择。通过 `FieldReader.read` 投影时自动固定受保护点。单独调用 `physics.project` 时可显式传 `fixed` 掩码。若乘法要求全局投影后的值，先投影再用 `corrected @ v`，向量长度应与矩阵列数相符。分层文件的流式乘法只做分组增益和精确值恢复。

## 命令行

准备含键 `W` 的 `matrix.npz` 和 `importance.npz`、方阵 `field.npy`，以及对应列数的两个一维向量。输出路径不能已存在。

```powershell
fq pack matrix.npz model.fq --adaptive --weights importance.npz --metric absolute
fq matvec model.fq W v.npy product.npy
fq field-plan field.npy --layers 64 64 32 --group-size 64 --outliers 2
fq field-pack field.npy data.fq --layers 64 64 32 --group-size 64 --outliers 2
fq field-read data.fq layer1.npy --layers 1 --symmetric
fq field-prefix data.fq preview.fq --layers 2
fq field-matvec data.fq field-vector.npy result.npy --layers 2
```

计划和编码均可加 `--bytes` 和 `--fields` 两个上限。`--mask` 接收布尔 NPY 文件，可以替代 `--outliers`。计算命令通过 `--library` 选择本机构建的动态库。自定义代价和物理投影使用 Python 接口。

### 周期速度场示例

```python
velocity = rng.standard_normal((2, 31, 32))
flow = fq.encode_field(velocity, layers=(64, 32), group_size=32)
condition = fq.physics.divergence_free(spacing=(0.25, 0.5))
projected = fq.decode_field(flow, constraints=condition)
print(condition.violation(projected))
```

要求周期边界，沿每个空间轴等间距，分量维放在首位，形状为 `(2, nx, ny)` 或 `(3, nx, ny, nz)`。命令行为 `fq field-read flow.fq velocity.npy --divergence-free 0.25 0.5`。这里的散度按后向差分定义。代码在频域剔除每个非零频率上沿差分符号共轭方向的分量，再在物理空间直接用差分检查。单独投影且没有固定点时保留平均速度。该操作需要整场 FFT 工作区。其他边界或离散格式需另写投影器。
