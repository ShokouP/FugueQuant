# FugueQuant SDK 0.2 使用指南

相关接口见 [Transformers](SDK-TRANSFORMERS.md)、[lm-evaluation-harness](SDK-LM-EVAL.md)、[S3](SDK-S3.md)、[ONNX](SDK-ONNX.md) 和 [C/C++ 接口](SDK-ABI.md)。可选依赖按需安装。

新增 [科学数组](SDK-SCIENCE.md)、[GGUF](SDK-GGUF.md)、[llama.cpp 压缩态计算](../integrations/llama-smoke/README.md)、[PyTorch、vLLM 和 SGLang](SDK-ENGINES.md)。各项测试使用的输入及限制见[完整验收记录](SDK-INTEGRATIONS.md)。

在有多少空间这个问题上，先做一次规划就够了。是否值得这样压缩，还要看你的任务如何使用这些权重。

## 安装与第一次运行

本版使用 Python 3.10 及以上版本和 NumPy 1.26 至 2.x。源码目录下运行第一组命令。只有使用 PyTorch 接口时才需要安装 PyTorch。

```sh
python -m pip install .
python examples/sdk_offline.py
fq --version
```

收到安装包的读者可以直接用 `python -m pip install "fuguequant-0.2.0+sdk0.1-py3-none-any.whl"`。离线时若已满足 NumPy 依赖，可再加 `--no-index --no-deps`。若找不到 `fq` 命令，可用 `python -m fuguequant` 代替。这里的 0.2.0 对应编码器，sdk0.1 对应这次接口版本。

## 先定预算

```python
import fuguequant as fq

specs = {"left": ("BF16", (2, 1024)), "right": ("BF16", (2, 1024))}
roles = {"left": 32, "right": 32}
floor = fq.plan_specs(specs, roles=roles).minimum_bytes
p = fq.plan_specs(specs, roles=roles, budget=floor + 300)
print(p.feasible, p.minimum_bytes, p.actual_bytes, p.remaining_bytes)
print(p.next_upgrade_bytes, p.additional_bytes)
print(p.locate("right", group=1))
print(p.upgrade_threshold("right", group=1)["next"])
```

这个例子还剩 38 字节。下一组升档要花 262 字节，预算再加 224 字节就能升档。指定 `right` 的第 1 组要晚些轮到，需要再加 748 字节。组号从零起算。用 `next_upgrade()` 查询下一次变化，已经升满时返回 `None`。

- `MB` 按 1,000,000 字节算，`MiB` 按 1,048,576 字节算。预算包括 FQ 文件头、目录、代码、尺度、原样段和尾组填充。分词器、配置文件与恢复后的权重另计。
- 低于最低价时 `feasible=False`，另报最低价及缺口。压缩会拒绝写入。没给预算时沿用默认档位。可同时限制 `field_cap`，此时多给字节也未必能升档。
- 档位按现有分配顺序选择最长可行前缀。没有承诺这是所有组合中误差最小的方案。按目录叶数 `m` 建索引需要 O(m) 时间与空间，之后定位一组为期望 O(1)，查升档门槛为 O(log(m+1))。
- 对已有文件改变预算得到的是重规划。若 `hypothetical=True`，不能据此读取原文件。实际读取请用 `reader.locate`。为兼容旧接口，`fq.plan(numpy_mapping)` 保留原来的 Layout，传入 `budget=None` 获取新版规划对象。

## 公开 Hub 仓库

第一段只读文件清单、可选的分片索引和 Safetensors 文件头。请把本地路径写成 `Path` 或加上 `./`，避免和模型 ID 混淆。

```python
repo = "Qwen/Qwen3-0.6B"
p = fq.plan(repo, budget="480MB", revision="c1899de289a04d12100db370d81485cdf75e47ca")
print(p.feasible, p.actual_bytes, p.commit, p.http)
assert p.http["payload_bytes"] == 0
```

**执行下面这段才会读取权重。** 用上一步解析出的提交和 FQ 文件头摘要绑定两次操作。输出路径必须是新路径。

```python
if p.feasible:
    rec = fq.compress(repo, output="qwen.fq", budget="480MB", revision=p.commit,
                      expected_header_sha256=p.receipt()["header_sha256"])
    print(fq.verify("qwen.fq", expected_sha256=rec["sha256"]))
```

只支持匿名直连的公开仓库。服务器忽略 Range 时直接停止，无整包回退。摘要若来自刚生成的文件，只能核对两次操作是否一致。验证发布者身份还需独立可信的来源。详见 [Hub](SDK-HUB.md)。

## 本地权重和命令行

```sh
fq plan ./model/ --budget 8GB --next
fq compress ./model/ --budget 8GB -o model.fq
fq inspect model.fq
fq verify model.fq
fq decompress model.fq -o restored/ --max-shard-size 1GiB
fq locate model.fq model.layers.0.self_attn.k_proj.weight --group 0
fq threshold model.fq model.layers.0.self_attn.k_proj.weight --group 0
fq next model.fq
```

将张量名换成文件中实际存在的键。`inspect` 检查目录和字节账，`verify` 逐包解码并计算全文件 SHA-256，可加 `--sha256` 比对已知值。远程完整校验要读取整个文件。

`fq.compress` 接受单个 Safetensors、带索引的分片目录和索引 JSON。`fq.decompress("model.fq", "restored", max_shard_size="1GiB")` 写新目录和索引，也可以输出单个 `.safetensors`。分片上限按权重净荷计算，单张超限张量独占一片，头和索引另计。详见 [Safetensors](SDK-SAFETENSORS.md)。

## PyTorch 与 NumPy

```python
import torch

m = torch.nn.Linear(128, 64, device="cpu")
info = fq.compress(m, "linear.fq", budget="7kB")
other = fq.load_into(torch.nn.Linear(128, 64), "linear.fq")
state = fq.load_state_dict("linear.fq", aliases=info["aliases"])
fq.compress(m.state_dict(), "linear-state.fq", budget="7kB")
```

使用稠密 CPU 权重。meta 模块可规划，不能压缩。共享参数最好直接传模块，或用 `state_dict(keep_vars=True)`。别名映射请随收据另存。加载时目标模块应具有相同的名称、形状、类型和绑定关系，且来自可信实现。自定义加载钩子的副作用由调用者管理。

```python
import numpy as np

x = np.linspace(-1, 1, 8192, dtype="f4").reshape(128, 64)
data = fq.encode(x, budget="6kB")
y = fq.decode(data)
print(len(data), np.sqrt(np.mean((x-y)**2)))
```

单数组支持非空、有限的 FP16、FP32、FP64 等实浮点值。少于 1,024 个值默认原样存放。较长的 FP64 信号会经过 FP32/BF16，恢复类型不能恢复被丢弃的精度。若要原样保存，使用 `fq.compress(x, "raw.fq", roles={"array": 0})`。NumPy 权重字典中的 `uint16` 表示 BF16 位模式。科学数据要另验量纲、误差和后续计算。

## 随机读取与适用范围

```python
with fq.open("model.fq") as r:
    key = next(iter(r.keys()))
    print(r.locate(key, group=0))
    values = r.read_group(key, group=0)
    # 只在确有 MoE 层和相应命名时使用
    # expert = r.read_expert(layer=12, expert=37)
```

也可传带固定版本的 HTTPS 文件地址，或传 `hf://owner/repo/file.fq` 并指定 `revision`。`read_expert` 识别常见编号和三维堆叠专家。其他命名按 `expert_tensor(name, expert)` 明确选取首轴。验证指定组可给 `read_group` 传 `expected_sha256`，这只检查该组。

[离线例子](../examples/sdk_offline.py) 与 [验收记录](SDK-ACCEPTANCE.md) 给出可复算的数值。存储、加载内存、推理延迟和任务精度分别计量。
