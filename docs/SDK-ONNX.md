# ONNX initializer round trip · ONNX 初始化器往返

Install the optional `onnx` extra. Use a **trusted local inference graph**.
An FQ archive stores the dense floating initializers in the top-level graph.
Keep the model protobuf, its non-floating constants and any files needed
for those constants. The FQ budget applies only to the archive.

需要可选的 `onnx` 依赖。使用可信本地图。FQ 只保存顶层浮点初始化器，保留原图
结构、整数和布尔常量及其仍需的外置文件。预算只约束 FQ 文件。以下输出须为新路径。

```python
import fuguequant as fq

p = fq.plan("input.onnx")
print(p.source_bytes, p.actual_bytes)
receipt = fq.compress("input.onnx", output="weights.fq",
                      expected_header_sha256=p.receipt()["header_sha256"])
result = fq.decompress("weights.fq", "rebuilt.onnx", graph="input.onnx",
                       external_data=True, expected_sha256=receipt["sha256"])
print(result["graph_bytes"], result["external_bytes"])
```

```shell
fq plan input.onnx
fq compress input.onnx -o weights.fq
fq decompress weights.fq -o rebuilt.onnx --graph input.onnx --external-data
```

## What is preserved

- FLOAT, FLOAT16, BFLOAT16 and DOUBLE initializers must match the template's
  names, shapes and types exactly. Compression can be lossy. The recovered
  values are the archive's native reconstructions. Integer and boolean
  initializers come from the template. Node attributes, including embedded
  Constant tensors, remain part of the graph. Matching layouts alone cannot
  establish that the graph is the intended one. Keep a trusted graph digest.
- `fq.plan` and `fq.compress` accept a path or a self-contained ModelProto.
  A ModelProto is copied. A path loads the protobuf into memory. External
  files are inspected by size and identity at planning and read by extent
  during encoding. Embedded typed fields use the existing ONNX adapter.
- Restore writes a new self-contained ONNX file by default. With
  `external_data=True` it streams decoded floating weights into a new
  sibling `rebuilt.onnx.data`, with relative locations and explicit offsets
  and lengths. Keep both files together. Old external floating weights can
  be absent during restoration. External integer and boolean constants must
  still be available and are embedded in the new graph.
- Restore invokes the [ONNX checker by file path](https://onnx.ai/onnx/api/checker.html)
  and cleans up its own outputs on a caught failure. Two-file creation
  is not atomic across a process crash. Consume the model only after success.
  The receipt counts graph and sidecar bytes separately. `initializer_bytes`
  counts the decoded floating weights once.

恢复时逐项匹配名称、形状和类型。编码过的浮点张量采用解码后的值。整图和
非浮点常量沿用模板，名称形状相同也无法证明模板正确。外置模式生成
`rebuilt.onnx` 和 `rebuilt.onnx.data`，两文件须放在一起。被替换的旧浮点
侧文件可缺失，仍需用到的整数或布尔常量必须存在。默认内嵌模式会在内存中构造
整份输出。成功返回前会运行 ONNX 格式检查，不执行输入图。

## Supported scope

Use one dense inference graph with no local functions, training records,
nested subgraphs or sparse data. External attribute tensors, segmented or
empty initializers, strings, complex, packed and float8 types are outside
this adapter. Graph protobufs must fit below 2 GiB. Non-floating constants
must fit in the output protobuf. Keep input files stable throughout.

For [external data](https://onnx.ai/onnx/repo-docs/ExternalData.html),
use regular files inside the model directory without links. Only relative
forward-slash locations and optional decimal offset and length fields are
accepted. Omitted length means the extent reaches EOF. Overlaps, checksums,
basepath overrides and extra keys are rejected. File stamps detect ordinary
changes and do not authenticate the data. Use a trusted directory.

只支持单层稠密推理图。子图、训练信息、本地函数、稀疏或空初始化器以及外置
属性张量不在范围内。图 protobuf 须小于 2 GiB。外置文件限图目录内普通文件，
不得有链接，描述只接受相对位置及可选十进制偏移和长度。未给长度时要求该张量至
文件末尾。压缩阶段拒绝重叠数据段。需校验文件内容时另行保留可信摘要。

The offline tests include a generated Gemm and Reshape graph. Both export
modes run on ONNX Runtime's single-threaded CPU provider. The numerical
reference uses the **decoded** initializers. This checks deployment
interoperability and gives no quality guarantee for a trained model.

```shell
python -B -X utf8 -m unittest -v tests.test_sdk_onnx
```
