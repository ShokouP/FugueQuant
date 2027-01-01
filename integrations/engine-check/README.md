# Offline checks of the serving interfaces

[The SDK adapters](../../docs/SDK-ENGINES.md) can run at three test levels.

1. `python -m unittest tests.test_sdk_engines` uses small PyTorch modules and
   substitutes for framework interfaces. It checks registration, weight mapping,
   storage aliasing, row order, staged versus packed paths and fail-closed cases.
2. `pinned.py` uses selected upstream Python definitions from trusted local
   checkouts. It executes the original loader dispatch, registration hooks,
   default weight loading, method base classes, and `ReplicatedLinear.forward`
   on a small synthetic projection. This isolates the actual call conventions
   without installing the serving stacks.
3. End-to-end generation would additionally require the installed Linux
   engines, their compiled extensions, a compatible model and its mapping,
   workers, scheduling, and the requested target hardware. This repository
   reports the first two checks separately from operator tests.

## Reproduce the pinned check

Use the actual package roots from these revisions:

* [vLLM 770a0d5](https://github.com/vllm-project/vllm/tree/770a0d5eab903ce8c34f7fd24334cb190dabae94/vllm)
* [SGLang 48602b7](https://github.com/sgl-project/sglang/tree/48602b700b00aab999a28a1925c8012bec4c604a/python/sglang)

```sh
python -B integrations/engine-check/pinned.py /local/vllm/vllm /local/sglang/python/sglang
```

Start a new process with Python 3.12, PyTorch, NumPy and the SDK installed.
The script accepts eight exact source fingerprints after CRLF normalization.
It extracts specified functions or class members from their syntax trees
and executes only those pinned definitions. The framework modules in the
test process are temporary substitutes. Configuration, logging, device
contexts, distributed filters, the unquantized placeholder and unrelated
services are stubbed. The default model in this test stitches rows of Q, K
and V using actual decoded tensors. FQ verifies row identity before it
removes the staged weight. The forward call goes through the upstream
replicated layer wrapper into the FQ CPU packet operator.

For the supplied 9 × 73 fixture each path reports 904 resident payload bytes
and 27 checked outputs. Our maximum absolute difference from FP64 reference
accumulation rounded to FP32 was zero on both paths. This says nothing
about initialization of the full framework, automatic name discovery,
TP sharding or server performance. The [Triton example](../../examples/packed_linear.py)
tests the operator separately.
