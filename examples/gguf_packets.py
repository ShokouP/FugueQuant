"""Generate four private-format GGUF fixtures and independent FP32 references."""

import argparse
import json
import struct
from pathlib import Path

import numpy as np

import fuguequant as fq
from fuguequant.gguf import build_header
from fuguequant.gguf_native import export


def generate(folder):
    folder.mkdir()
    architecture = b"fq-fixture"
    meta = {"general.architecture": (8, struct.pack("<Q", len(architecture)) + architecture)}
    results = []
    for d in [16, 32, 64, 128]:
        shape = (3, 128 if d == 128 else 1024)
        x = np.linspace(-0.5, 0.5, np.prod(shape), dtype="<f4").reshape(shape)
        if d == 128:
            x = fq.bf16_bits(x)
        h, offsets, n = build_header(meta, {"w": (30 if d == 128 else 0, shape, x.nbytes)})
        assert offsets["w"] == len(h)
        template = folder / f"template{d}.gguf"
        template.write_bytes(h + x.tobytes() + bytes(n - len(h) - x.nbytes))
        blob = fq.dumps({"w": x}, roles={"w": d}, profile="qm41" if d == 128 else "standard")
        (folder / f"d{d}.fq").write_bytes(blob)
        result = export(blob, template, folder / f"d{d}.gguf")
        results.append(result)
        with fq.open(blob) as reader:
            (folder / f"d{d}.f32").write_bytes(reader.tensor("w").astype("<f4").tobytes())
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="new directory")
    print(json.dumps(generate(parser.parse_args().folder), indent=2))
