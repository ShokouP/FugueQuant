# Local safetensors I/O · 本地 Safetensors 读写

The SDK uses NumPy and the Python standard library. It reads local tensor files
without executing model code. Both examples use existing inputs and **new**
output paths. Choose an existing parent directory.

SDK 仅依赖 NumPy 和 Python 标准库。以下示例只读取本地权重，不执行模型代码。
输入须已存在，输出须为已有父目录下的新路径。

```python
import math
from fuguequant import Layout, Reader
from fuguequant.safetensors import SafeSource, export

with SafeSource("checkpoint") as src:
    layout = Layout.from_specs(src.specs)
    print(layout.receipt()["bytes"])
    key = next(iter(src.specs))
    dtype, shape = src.specs[key]
    x = src.read(key, 0, min(16, math.prod(shape)))
    src.check_stamps()

with Reader("weights.fq") as reader:
    receipt = export(reader, "restored", max_shard_size=2_000_000_000)
    print(receipt["bytes"], receipt["index"], receipt["oversized"])
    # For a single file, use export(reader, "weights.safetensors").
```

## Reading

- Pass a single `.safetensors` file, a JSON index, or a directory. Directory
  discovery requires one `*.safetensors.index.json`, or exactly one
  `*.safetensors` file if no index exists. A direct file path reads only that
  file. An index selects only referenced shards and must name every tensor in
  them exactly once. Each referenced file must resolve inside the index folder.
- `src.specs[name]` gives `(dtype_label, shape_tuple)`. Opening inspects headers
  and the index. `read(name, start, count)` uses **element** units in flattened
  C order and returns a new contiguous 1D NumPy array. Only one shard handle
  stays open. Size each request to fit memory. BF16 uses little-endian
  `uint16` bits, convertible with `fuguequant.bf16_float`.
- `check_stamps()` compares the identity, size and modification time of files
  used at open, including the index. Each read checks the current handle.
  Keep files stable during conversion. Metadata checks cannot authenticate
  contents or catch all concurrent edits. Close with `with` or `close()`.

## Writing

- A `.safetensors` output names a single file. Other outputs create a directory
  with numbered shards and `model.safetensors.index.json`, even for one shard.
  A single-file request requiring multiple shards raises `ValueError`.
- `max_shard_size` is a positive integer **payload byte** target or `None` for
  one shard. Tensors are grouped in name order. Each oversized tensor gets its
  own shard and appears in `oversized`. Headers and the index add bytes.
  The receipt gives `bytes = payload_bytes + header_bytes + index_bytes`.
- Export reads at most 262,144 elements per call with `native=True`. Shapes,
  scalar rank, dtypes and reconstructed native values follow the FQ reader.
  Source annotations, model configuration and extra model-specific padding
  are outside this export. Coded weights retain their quantization error.
- New paths are opened exclusively. On an exception the writer attempts to
  remove only its own outputs. A process crash can leave incomplete files.
  Wait for a successful return before consuming the result.

## Format checks

`parse_header(header, file_size)` takes exactly the 8-byte little-endian
length prefix plus the UTF-8 JSON header, and the physical file size. It returns
`name -> (dtype_label, shape_tuple, absolute_offset_bytes, nbytes)`. Data spans
must cover the whole payload with no gaps or overlaps. `parse_index(data)`
returns the JSON `weight_map`. Its filenames match
`[A-Za-z0-9_][A-Za-z0-9_.-]*\.safetensors` with a 255-character limit.
Device names and case collisions are rejected. Index metadata is advisory.
Both parsers reject duplicate JSON keys.

The 64 MiB limit applies to each header body and the index independently.
Supported labels are `BF16 F16 F32 F64 I8 U8 I16 I32 I64 BOOL`. Rank zero is
valid. FQ requires nonempty tensors, rank at most 32 and fewer than 2⁶⁰
elements per tensor. The name `__metadata__` is reserved.

## 中文要点

- 可传单文件、JSON 索引或目录。目录内优先使用唯一的
  `*.safetensors.index.json`，没有索引时要求恰有一个 `*.safetensors`。
  直接传某一分片只会读取该文件。索引必须与所指各片的键集合及所属关系一致。
  分片须在同一目录，文件名规则见上，拒绝路径越界、设备名和大小写冲突。
- 打开时只读索引和文件头。每个头正文及索引分别限 64 MiB。
  `read` 的起点和计数按展平后的元素数计算，返回一维连续数组。
  BF16 保留为小端无符号 16 位位型。支持上列十种类型和标量，拒绝空张量。
  `check_stamps()` 检查索引和分片的文件身份、大小和修改时间，不能代替内容摘要。
- 指定 `.safetensors` 输出时只写单文件。目录模式始终写分片和索引。
  分片目标按原生张量数据字节计算，默认一片。超大张量独占一片，
  超出项目列入 `oversized`。实际字节还包括文件头及索引。
  若需多片，指定单文件会报错。写入失败时尽力清理本次新建的文件。
- 导出依据 Reader 的原生还原值，每次最多读取 262,144 个元素。
  量化误差仍然保留。此接口不补齐原模型特有的填充行，也不复制模型配置或原始注释。

Run `python -B -m unittest tests.test_sdk_safetensors` from the repository root.
The optional interoperability test uses the external `safetensors` package.
