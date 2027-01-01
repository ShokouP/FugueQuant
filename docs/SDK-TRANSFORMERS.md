# Loading local Transformers models · 本地加载 Transformers 模型

Install the optional dependencies with `python -m pip install ".[transformers]"`
from a source checkout. Supply the model configuration yourself. The FQ file
contains tensor names, native shapes, dtypes and encoded values. Text generation
also needs a compatible tokenizer, which can live in a separate directory.

```python
import torch
import fuguequant as fq
from fuguequant.transformers import load_tokenizer

model = fq.from_pretrained("weights.fq", config="./cfg")
tokenizer = load_tokenizer("./tok")
inputs = tokenizer("Example", return_tensors="pt")
with torch.inference_mode():
    logits = model(**inputs).logits
print(logits.shape)
```

## What gets loaded

- `source` accepts a local FQ file or its bytes. `config` accepts a trusted
  Transformers configuration object, a local JSON file, or a directory with
  `config.json`. `load_tokenizer` takes a local tokenizer directory. Local
  lookups disable remote code. Use trusted local assets and model classes.
- The default is [AutoModelForCausalLM](https://huggingface.co/docs/transformers/en/model_doc/auto).
  For a checkpoint of a bare backbone use `auto_class=transformers.AutoModel`.
  Pass the exact architecture that supplied the native PyTorch state dict.
  The SDK does not strip key prefixes, rename tensors, resize embeddings, apply
  adapters, or replay model-specific checkpoint conversion hooks.
- `expected_sha256=...` checks the whole FQ archive against a trusted digest
  before construction. Keep separate version records for the configuration
  and tokenizer. A compatible key set and shape alone cannot check token
  meanings, positional encoding choices or other settings outside the tensors.
- An omitted dtype or `dtype="auto"` selects the archive's floating dtype
  when uniform. Mixed archives use the supplied configuration. You can request
  a construction dtype, e.g. `dtype="bfloat16"` or `dtype=torch.float32`.
  The model must still match every stored native dtype and shape. A mismatch
  raises an error. A quantized model configuration is unsupported.
- Every required input must have a stored tensor. If the destination ties
  multiple names to the same storage, any one of them suffices. If several
  are stored, their reconstructed native bytes must agree. Unknown keys and
  missing independent tensors are errors. The resulting model is in CPU
  evaluation mode with the configured weight sharing.
- The model resides **fully decoded in CPU RAM**. The loader fills it in
  bounded blocks of up to 262,144 elements, checking tied copies as it goes.
  This avoids building a second complete state dict. Allow extra space for
  model construction, buffers and subsequent inference. Weights coded with a
  lossy FQ role retain their reconstruction error.

## Verification

Run `python -B -m unittest -v tests.test_sdk_transformers`. The fixture creates a
tiny, untrained GPT-2 and WordLevel tokenizer locally. Tests compare FP32 logits
to a separately restored FQ state, inspect BF16 bits and exact ties, and exercise
wrong keys, shapes, dtypes and checksums. They cover a causal LM and a bare
backbone. No model repository or evaluation dataset is required.

## 中文要点

从源码目录安装 `python -m pip install ".[transformers]"`。权重、架构配置、
分词器分别由调用者提供。配置可传本地 JSON、含 `config.json` 的目录或可信
配置对象。默认使用因果语言模型，纯骨干权重可指定 `auto_class=transformers.AutoModel`。
即使所有权重键和形状均匹配，仍需自行核对词表语义、位置编码等配置。
可选摘要只覆盖 FQ 文件。

加载器按原生 PyTorch 键、形状和类型检查，拒绝缺项、额外项和冲突的绑定权重。
目标模型原本绑定的多个名字只需存一份。加载后返回 CPU 上处于 `eval()` 状态的模型。
模型整体以还原后的数据类型驻留内存，权重按块写入。量化误差仍然保留。
本接口不执行上游特有的键名重写、适配器合并或权重转换。
离线小样与 [lm-evaluation-harness 接口](SDK-LM-EVAL.md) 的测试均无需下载模型。
