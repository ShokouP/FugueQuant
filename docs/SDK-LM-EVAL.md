# Evaluation harness · 评测接口

Install `python -m pip install ".[lm-eval]"` from the project root. The adapter
registers `fuguequant` in the current [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md)
process. It uses the harness's Hugging Face adapter with a preloaded local
decoder-only model and a separate local tokenizer.

## Python

```python
from fuguequant.lm_eval import create_lm
from lm_eval.api.instance import Instance

lm = create_lm(
    "weights.fq", config="./cfg", tokenizer="./tok", device="cpu", batch_size=1
)
request = Instance("loglikelihood", {}, ("The result is", " correct"), 0)
print(lm.loglikelihood([request]))
```

`create_lm` registers the adapter automatically. For registry-based code,
call `from fuguequant.lm_eval import register` and then `register()` before
`lm_eval.api.registry.get_model("fuguequant")`. Repeated registration in the
same process returns the same class. Methods include `loglikelihood`,
`loglikelihood_rolling` and `generate_until`.

## Command line

```text
fq-lm-eval run --model fuguequant --model_args pretrained=weights.fq,config=./cfg,tokenizer=./tok --device cpu --batch_size 1 --tasks TASK
```

Replace `TASK` with a configured harness task. The equivalent module invocation
starts with `python -m fuguequant.lm_eval`. The wrapper with no arguments prints
usage. Use `run --help` to inspect harness options. A separate stock `lm-eval`
process has its own registry.

Use a fixed positive batch size and one CPU process. Supply the matching
configuration and tokenizer directories, including an EOS token. Token IDs
must fit the embedding and output tables. The optional `expected_sha256`
checks only the FQ archive. See [local loading](SDK-TRANSFORMERS.md) for memory,
dtype and naming requirements. The harness may print its standard notice about
a preinitialized model. This mode leaves model construction to FugueQuant.

**Task selection is separate from local model loading.** The adapter makes no
Hub request for model metadata. The harness can fetch datasets, run task code
or log results when asked. For offline work supply trusted local tasks and data,
set `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1`, and leave remote reporting off.

## Offline check

`python -B -m unittest -v tests.test_sdk_lm_eval` builds a miniature untrained
GPT-2, an eight-token WordLevel tokenizer and two in-memory documents. The
test checks real registration and harness requests, compares one-token log
likelihood to PyTorch, and checks the evaluator's aggregate perplexity by
direct computation. These checks exercise the adapter without measuring the
quality of a pretrained model.

## 中文要点

在源码目录中安装 `python -m pip install ".[lm-eval]"`。可调用 `create_lm`
或用上面的 `fq-lm-eval` 命令。注册只对当前 Python 进程生效。无参数启动仅显示
用法。请显式指定 `--model fuguequant --device cpu` 和正整数批大小。
当前适配器支持单进程 CPU 上的因果语言模型，需自备本地配置和含 EOS 的分词器。
词元编号必须在模型输入和输出表的范围内。

本地加载权重与选择评测任务分别处理。框架可能按所选任务下载数据或执行任务代码。
离线测试只用人工创建的微型模型和两条内存文档，不读取公开测评集。
测试核对单步对数概率、滚动打分、生成调用及汇总困惑度，不能据此判断模型质量。
