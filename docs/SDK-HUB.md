# Public Hub inputs · 公开模型仓库

Use a public model ID to inspect a checkpoint before deciding whether to
compress it. Planning fetches the Hub file list, the optional shard index and
the safetensors headers. Compression then streams the weight payload. The
SDK uses NumPy and the Python standard library. It does not load a model,
execute repository code or cache a checkpoint on disk.

先读取公开模型元数据，确认预算合适后再流式压缩。规划只请求文件清单、可选的
分片索引和 safetensors 文件头。压缩会读取所有所需权重。SDK 不加载模型、不执行
仓库代码，也不在磁盘上缓存权重。以下第一段只规划，第二段会下载权重并写新文件。

```python
from fuguequant.sdk import plan, compress

repo = "Qwen/Qwen3-0.6B"
p = plan(repo, revision="main")
report = p.receipt()
print(p.commit, p.source_bytes, report["http"])
assert report["http"]["payload_bytes"] == 0
```

To bind two calls to the same snapshot, pass the resolved commit and keep
the same folder, profile, roles and budget. The optional header check binds
the selected FQ layout. Use a new output path.

```python
result = compress(repo, "qwen3.fq", revision=p.commit,
                  expected_header_sha256=report["header_sha256"])
print(result["bytes"], result["sha256"], result["http"])
```

两次调用之间分支可能更新。复用 `p.commit` 可锁定版本，子目录、档位配置、角色
和预算也应相同。`expected_header_sha256` 核对选定的 FQ 目录。它不验证源权重。
如需仅获取一个张量的片段，可直接使用下面的接口。

```python
from fuguequant.hub import HubSource

with HubSource(repo, revision=p.commit, subfolder="", timeout=30) as src:
    name = min(src.specs)
    label, shape = src.specs[name]
    x = src.read(name, 0, 1)
    print(label, shape, x, src.stats)
```

## Reading and accounting · 读取与核算

- The Hub [model API](https://huggingface.co/docs/hub/en/api) resolves the
  revision once per source. All subsequent file URLs use the returned
  40-digit hexadecimal commit. Supply a trusted HTTPS mirror via `endpoint`
  if needed. Each folder must contain one `*.safetensors.index.json` or, in
  its absence, one `*.safetensors` file. Every indexed shard must be listed
  and contain exactly the indexed keys. See [the parser limits](SDK-SAFETENSORS.md).
- The first range reads the eight-byte length, then only the declared
  [safetensors header](https://huggingface.co/docs/safetensors/en/metadata_parsing).
  Limits are 8 MiB for API JSON, 64 MiB for index JSON, 64 MiB for all shard
  header JSON combined, 1,024 shards and 1,000,000 tensors.
- `read(name, start, count)` uses element offsets in C order. It returns a new
  flat contiguous array, with BF16 as little-endian uint16 bit patterns.
  Size the result to fit RAM. One shared buffer holds up to 8 MiB. Read-ahead
  joins short tensors only when adjacent in FQ name order and in the same
  shard's byte order. A tensor of at least 8 MiB is read separately.
- `stats` is a snapshot. `api_bytes`, `index_bytes`, `header_bytes` (including
  length prefixes) and `payload_bytes` count accepted response bodies.
  `header_requests` and `payload_requests` count successful ranges.
  Redirects, failed attempts, HTTP headers and transport overhead are excluded.
  A fresh complete FQ pass reads each payload byte once. Arbitrary small
  slices can fetch more than requested, and revisiting evicted blocks can
  fetch them again. These counters are separate from the archive size.

读取单位为元素，返回一维连续数组。BF16 保存为小端 uint16 位型。每次读取按
请求大小分配输出，共用一块最多 8 MiB 的预读缓存。只有同一分片内物理连续、
且在 FQ 键序中相邻的小张量才会合并。从刚打开的源按 FQ 顺序完整读取一遍时，
`payload_bytes` 等于原始权重字节数。随机读取可能触发预读或重复取回。
`stats` 只统计成功响应体和成功的范围请求，排除重定向、失败重试及协议开销。

## Remote FQ ranges · 远程 FQ 字节范围

```python
from fuguequant.hub import resolve_file, HTTPRangeReader

# Replace both names with a public repository and an existing FQ file.
commit, url = resolve_file("owner/repo", "weights.fq", revision="main")
with HTTPRangeReader(url, probe_size=16, commit=commit) as f:
    prefix = f.read_at(0, 16)
    print(f.size, prefix, f.stats)
```

`read_at(offset, count)` requires an exact in-bounds byte span and leaves the
cursor alone. `seek`, `tell` and `read(size)` operate on the cursor. A read
needs an explicit count up to 64 MiB, split into requests of at most 8 MiB.
The initial probe accepts 1–16 bytes and defaults to one. Responses must
have status 206, the requested `Content-Range`, stable total length and a
consistent ETag once supplied. **HTTP 200 for a range fails before the
response body is consumed.** There is no full-download fallback.

Connections are anonymous and direct. The SDK does not read Hub tokens,
cookies, netrc or proxy settings. Plain HTTP is restricted to numeric
loopback for tests. Each request permits up to five redirects, one retry
for transient errors or a mismatched range, and a per-socket timeout
(default 30 s, maximum 3,600 s). A retry can add a range-specific query
to the original query-free URL. Signed redirect URLs are never reused as
the next request's source. Choose a trusted host and immutable file URL.
Length, ETag and revision checks cannot authenticate arbitrary content.

字节读取每次最多 64 MiB，拆成至多 8 MiB 的范围请求。服务器若忽略 Range
返回 200，SDK 会在读取响应体前中止，不回退到下载整包。网络仅支持匿名直连，
不使用令牌、Cookie 或环境代理。公开地址须为 HTTPS，本机数字回环地址可用 HTTP
测试。每次最多跟随五次重定向、重试一次，超时按套接字计。请使用可信站点与固定
版本。长度、ETag 和版本核对无法代替独立的完整内容校验。

Offline tests use a single-threaded loopback server. 本机测试不访问公开仓库。

```shell
python -B -X utf8 -m unittest -v tests.test_sdk_hub
```
