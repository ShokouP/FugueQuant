# SDK 0.1 首批验收

以下记录对应 v0.2.0 的独立 SDK 分支。验证对象是布局、I/O 与编码一致性。没有用这些小样推断模型质量、吞吐或显存收益。

| 输入 | 操作 | 结果 | 复核范围 |
|---|---|---|---|
| 2 个 8,192 值的 FP32 矩阵 | 8,000 B 上限，压缩、按组读取、导出 | 规划与实长均为 7,768 B，余 232 B，再给 30 B 可升一级 | [离线示例](../examples/sdk_offline.py)，分片与重建值逐字节相符 |
| 公开 tiny-random-bert | 220,000 B 上限，100 张量 | 成品 219,641 B，余 359 B | 规划净荷 0 B，压缩读取 509,452 B，6 个分片全部核对 |
| Qwen3-0.6B | 480,000,000 B 上限，311 张量 | 预计 479,999,581 B，余 419 B | 仅依据公开 Safetensors 元数据，未生成权重包 |
| Qwen4-35B-A3B 12.70 GB FQ | 目录和一个专家组 | 头 125,824 B，偏移 538,226,944，组 258 B，解出 1,024 值 | 只核该组，未读整包 |
| Qwen4-35B-A3B 23.81 GB FQ | 阈值反查 | 预算 23,810,898,668 B，文件 23,810,898,580 B，下一步要 262 B，再补 174 B | 只读目录，门槛前一字节 d64，达到门槛 d32 |

第三行最低价 189,517,917 B，最高价 757,596,765 B。最后一行变动位于 `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_96.weight` 的第 11,350 组，对应从零起算第 90,800 到 90,807 行。下一档门槛是 23,810,898,842 B。这是给定分配路径的下一次变化。

## 版本与实际数据

- [tiny-random-bert](https://huggingface.co/hf-internal-testing/tiny-random-bert/tree/f171d7baecaf37b5da5a3616d8833b9969753535) 用标准配置。文件头 10,760 B，3 次权重请求。成品 SHA-256 为 `7c32d91151d21709b674fcb29310ed1e4a3642deb709abf2b2089141e60ff5aa`。导出的分片按净荷 100,000 B 切分，两个大张量各独占一片，重建后共 528,227 B，含头和索引。对照对象是 FQ 解码值。
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) 只读清单、形状、类型和文件头。规划未验证所有数值可编码。
- [Qwen4 的 12.70 GB 版本](https://huggingface.co/Shokou1/Qwen4-35B-A3B-FugueQuant/tree/ba99582d20da530502116fa275285b6fdfcdcc92) 的 `model.language_model.layers.0.mlp.experts.down_proj` 第 0 组 SHA-256 为 `663542c0027f5ff6d5851c1eff79b987e8c17f593233d65cda9636a7fc6db389`。详见[选组示例](../examples/qwen4_preview.py)。
- [Qwen4 的 23.81 GB 版本](https://huggingface.co/Shokou1/Qwen4-35B-A3B-FugueQuant/tree/25c48c07efa637fb6093cfd254b6771981f519db) 独立核过文件头及长度。还可使用上一行相同的目录重新规划，两者实际存储的档序不同。
- 表内网络字节指已成功读取的对应数据，未把协议头、重试或其它请求算作权重净荷。软件包不包含以上模型权重。

## 离线回归

在源码根目录运行，网络协议测试仅启动本机回环服务。可选依赖缺失的测试会列为跳过。

```sh
python -B -X utf8 -m unittest discover -v
python -m examples.sdk_offline
```

覆盖整数门槛、空阶段、尾包、绑定参数和重叠存储、越界、错误摘要、文件中断、分片及忽略 Range 的服务。小型合成样本用于验证协议与账目。只依据文件大小或结构检查无法判断未知模型的效果。
