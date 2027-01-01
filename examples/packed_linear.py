"""Run the FQ linear operator on tiny deterministic arrays. No pretrained weights."""

import argparse
import json
import os

import numpy as np
import torch

import fuguequant as fq
from fuguequant.layout import settings
from fuguequant.runtime import PackedLinear


def samples():
    for d in (16, 32, 64, 128):
        rng = np.random.default_rng(948 + d)
        shape = (9, 128) if d == 128 else (4, 311)
        x = rng.normal(size=shape).astype("f4")
        if d == 128:
            blob = fq.dumps({"w": fq.bf16_bits(x)}, roles={"w": 128}, profile="qm41")
        else:
            blob = fq.dumps({"w": x}, roles={"w": d})
        yield f"d{d}", blob, ["w"]
        if d >= 64:
            continue
        q = int(settings("qm41")[str(d)]["q"])
        for label, shape in [("cut", (2, 128)), ("padded", (3, 13))]:
            a = {"w": rng.normal(size=shape).astype("f4")}
            if label == "padded":
                a["fused"] = rng.normal(size=shape).astype("f4")
            blob = bytearray(fq.dumps(a, roles=dict.fromkeys(a, d)))
            with fq.open(blob) as r:
                (span,) = r.runs["w"]
            for i in range((span.size - 2) // 16):
                off = span.offset + 16 * i
                blob[off : off + 16] = (q // 2 + i % 2).to_bytes(16, "little")
            blob[span.offset + span.size - 2 : span.offset + span.size] = b"\x00\x3c"
            yield f"d{d}-{label}", bytes(blob), list(a)
    a = {"w": np.random.default_rng(37).normal(size=(2, 1057)).astype("f4")}
    p = fq.plan(a, budget=0, roles={"w": 32})
    yield "mixed", fq.dumps(a, cap=p.minimum_bytes + 262, roles={"w": 32}), ["w"]


@torch.inference_mode()
def check(device, library=None):
    if device == "cuda" and (os.getenv("TRITON_INTERPRET") == "1" or not torch.cuda.is_available()):
        raise RuntimeError("use a CUDA device with the Triton interpreter disabled")
    if device == "interpreter" and os.getenv("TRITON_INTERPRET") != "1":
        raise RuntimeError("set TRITON_INTERPRET=1 before importing Triton")
    torch.set_num_threads(1)
    target = "cuda" if device == "cuda" else "cpu"
    kernel = "cpu" if device == "cpu" else "triton"
    cases = []
    for name, data, keys in samples():
        with fq.open(data) as r:
            reference = torch.cat([torch.from_numpy(r.tensor(k)).double() for k in keys])
            packed = PackedLinear.from_archive(
                r, keys, device=target, kernel=kernel, library=library
            )
        x = torch.linspace(-0.45, 0.66, reference.shape[1] * 4).reshape(2, 2, -1).transpose(0, 1)
        errors = {}
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            a = x.to(dtype)
            want = (a.double() @ reference.T).float()
            if dtype != torch.float32:
                bias = torch.linspace(-0.25, 0.33, len(reference)).to(dtype)
                want = (want + bias.float()).to(dtype)
                got = packed(a.to(target), bias.to(target)).cpu()
            else:
                got = packed(a.to(target)).cpu()
            if got.dtype != dtype or not torch.isfinite(got).all():
                raise ArithmeticError("bad output type or nonfinite value")
            diff = (got.float() - want.float()).abs()
            # FP32 reduction tolerance, plus one output rounding interval.
            tol = 3e-5 + (1e-5 + torch.finfo(dtype).eps) * want.float().abs()
            if not (diff <= tol).all():
                raise ArithmeticError(f"{name} {dtype} excessive error {diff.max().item()}")
            errors[str(dtype)] = diff.max().item()
        cases.append(
            {
                "case": name,
                "shape": list(reference.shape),
                "resident": packed.packed_bytes,
                "sign_corrections": packed.flips.numel(),
                "max_abs": errors,
            }
        )
    return {
        "path": device,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "cases": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "interpreter", "cuda"], default="cpu")
    parser.add_argument("--library", help="trusted local packet ABI 1 library for CPU")
    args = parser.parse_args()
    print(json.dumps(check(args.device, args.library), indent=2))
