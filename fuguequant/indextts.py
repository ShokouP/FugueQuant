"""Pack or recover the inference state of one pinned IndexTTS 2.5 component."""

from __future__ import annotations

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

from . import Reader, pack
from .adapters import from_torch
from .layout import need

# (original SHA-256, converted SHA-256). No dataset or model code is loaded.
COMPONENTS = {
    "gpt": (
        "43a8f4c30eccdf201958d3b9713511482c19d56dc20b0b1c4ee1e6b080b19d85",
        "bc6a7d6948c2e5f27c1de000d8bb865d60c640ee7cc43a73065eb6c9a5cf6dd5",
    ),
    "codec": (
        "d15cbed16a40f478438c961fb043f68dfa6353bf56c966761315db3433e9722c",
        "2e5001184d407a358defba090fb372db0bae797531900d3a9b37e9d5916bc597",
    ),
    "s2mel": (
        "9b1b0003fc189c94cc349758d7ebc25f903b7eb2de4602879959cc64ce816456",
        "7936a4f594dcc6e63cee55d1cff8ed698192c79779a5315a9430f78dad4538c6",
    ),
    "bigvgan": (
        "e95ba25972d3de0628d99cd156e9315a9c018899bf739988959ebe3544080ced",
        "c2ac83d75a847cdfcf6b517db701d48f9a71cefe996b44a70d5b8a4da37bc8a5",
    ),
}


def flatten(component, obj):
    if component == "codec":
        return obj["model"]
    if component == "bigvgan":
        return obj["generator"]
    if component == "s2mel":
        need(
            set(obj["net"]) == {"cfm", "gpt_layer", "length_regulator"}, "invalid S2Mel submodules"
        )
        return {m + "." + k: v for m, sub in obj["net"].items() for k, v in sub.items()}
    need(component == "gpt", "unknown component")
    return obj


def wrap(component, state):
    if component == "codec":
        return {"model": state}
    if component == "bigvgan":
        return {"generator": state}
    if component == "s2mel":
        net = {}
        for k, value in state.items():
            name, sep, rest = k.partition(".")
            need(sep and rest, "S2Mel submodule key missing")
            net.setdefault(name, {})[rest] = value
        need(set(net) == {"cfm", "gpt_layer", "length_regulator"}, "wrong S2Mel submodules")
        return {"net": net}
    need(component == "gpt", "unknown component")
    return state


def rebuild(component, original, output, backend=None):
    import torch

    h = sha256()
    with Path(original).open("rb") as f:
        while chunk := f.read(4 << 20):
            h.update(chunk)
    need(h.hexdigest() == COMPONENTS[component][0], "wrong original component digest")
    obj = torch.load(original, weights_only=True, mmap=True, map_location="cpu")
    receipt = pack(from_torch(flatten(component, obj)), output, backend=backend)
    receipt["matches_reference"] = receipt["sha256"] == COMPONENTS[component][1]
    return receipt


def recover(component, archive, backend=None):
    """Return the inference weights under the original top-level keys."""
    import torch

    with Reader(archive, expected_sha256=COMPONENTS[component][1], backend=backend) as r:
        state = {k: torch.from_numpy(r.tensor(k, native=True)) for k in r}
    return wrap(component, state)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("pack", "restore"))
    p.add_argument("component", choices=COMPONENTS)
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--library", type=Path, help="path to a trusted local CPU backend")
    a = p.parse_args(argv)
    try:
        need(not a.output.exists(), "choose a new output path")
        backend = None
        if a.library:
            from .native import Native

            backend = Native(a.library)
        if a.operation == "pack":
            info = rebuild(a.component, a.input, a.output, backend)
            print(json.dumps(info, sort_keys=True, indent=2))
            if not info["matches_reference"]:
                print("Output retained, reference digest differs", file=sys.stderr)
                return 1
        else:
            import torch

            obj = recover(a.component, a.input, backend)
            with a.output.open("xb") as fp:
                torch.save(obj, fp)
            print(f"{a.component}: {len(flatten(a.component, obj))} tensors")
        return 0
    except (ImportError, RuntimeError, OSError, ArithmeticError, ValueError, KeyError) as exc:
        print(f"fq-indextts: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
