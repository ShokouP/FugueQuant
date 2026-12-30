# IndexTTS 2.5 · component weights

[HF access](https://huggingface.co/Shokou1/IndexTTS-2.5-FugueQuant) · [Upstream model](https://huggingface.co/IndexTeam/IndexTTS-2.5/tree/c39ce5ba981572cb187443877ff559dfb246ce63) · [中文说明](#中文说明)

These are inference-weight components for a compatible IndexTTS 2.5 installation. The software here reads and writes weights on CPU. Reference audio, speakers, training data and a voice service are outside the package. Use only audio for which you have the necessary rights and consent. Follow the [bilibili model license](https://huggingface.co/IndexTeam/IndexTTS-2.5/blob/c39ce5ba981572cb187443877ff559dfb246ce63/LICENSE). The separate [NVIDIA BigVGAN generator](https://huggingface.co/nvidia/bigvgan_v2_22khz_80band_256x/tree/633ff708ed5b74903e86ff1298cf4a98e921c513) has its own MIT license.

| `component` | FQ file | Bytes | Corresponding original | Inference state |
|---|---|---:|---|---|
| `gpt` | `gpt.fq` | 415,699,919 | `gpt.pth` | top-level mapping |
| `codec` | `codec.fq` | 26,074,567 | `codec.pth` | `model` |
| `s2mel` | `s2mel.fq` | 53,172,492 | `s2mel.pth` | `net` with three submodules |
| `bigvgan` | `bigvgan.fq` | 57,456,581 | `bigvgan_generator.pt` | `generator` |

## Restore just what you need

Request access on the model page and agree to the terms. Use your own HF login locally. The CLI example downloads only the codec. Skip the download if already present. Use a fresh output folder and keep the originals intact.

```sh
python -m pip install ".[torch]" huggingface_hub
hf download Shokou1/IndexTTS-2.5-FugueQuant codec.fq --local-dir .
python -m fuguequant.indextts restore codec codec.fq rebuilt-codec.pth
```

The component tool checks the pinned FQ digest and restores the nesting shown above. It loads one component at a time. Optional local CPU acceleration is described in [VERIFY.md](VERIFY.md). To get the other components, request their filenames through the same download command, then run the corresponding lines.

```sh
python -m fuguequant.indextts restore gpt gpt.fq rebuilt-gpt.pth
python -m fuguequant.indextts restore s2mel s2mel.fq rebuilt-s2mel.pth
python -m fuguequant.indextts restore bigvgan bigvgan.fq rebuilt-bigvgan_generator.pt
```

For an existing Python integration, `from fuguequant.indextts import recover` gives `recover("codec", "codec.fq")["model"]` as a CPU state dict. Use the matching model definitions and check all keys on load. Keep the original configuration, text preprocessing, speaker and other auxiliary assets. No optimizer or training state is recovered. This is a lossy conversion. Successful decoding does not establish speech quality or speaker similarity.

## Rebuild locally

Use your authorized, unmodified original. `pack` checks the source digest before opening it with PyTorch's weights-only loader. It extracts the inference tensors and compares the compressed digest with the [reference values](../fuguequant/indextts.py). For the vocoder use the exact NVIDIA generator without the `_3msteps` suffix.

```sh
python -m fuguequant.indextts pack codec codec.pth local-codec.fq
```

## 中文说明

四个组件合计 552,403,559 B。前三件由 IndexTeam 原始权重转换，声码器来自 NVIDIA。下载前请到 HF 页面阅读并同意许可，只下载需要的组件。按表中的组件名调用 `restore` 可恢复推理所需的嵌套字典。`pack` 可从授权原件重新编码。只读单个张量时也可以直接用 `Reader`。源配置、文本处理、说话人及其他辅助模型需自行备齐，不要覆盖原件。请仅使用已获得充分授权和同意的音频。能够恢复权重本身不代表语音质量已经得到保证。
