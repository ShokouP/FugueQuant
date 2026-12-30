"""Local command-line interface for FugueQuant."""

import argparse
import json
import sys
import zipfile
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import Reader, __version__, pack, plan, unpack
from .adapters import load_arrays, save_npz, to_onnx


def _demo():
    """Deterministic toy weights. No data files or network."""
    i = np.arange(128 * 128, dtype=np.int32)
    a = ((i * 37 + i // 13) % 251 - 125).astype("f4") / np.float32(2048)
    return {
        "layer.k_proj.weight": a[:4096].reshape(32, 128).copy(),
        "layer.out.weight": a[4096:].reshape(96, 128),
        "layer.bias": np.zeros(96, "f4"),
        "step": np.array(3, dtype="<i8"),
    }


def _parser():
    root = argparse.ArgumentParser(prog="fq", description="Local CPU weight codec")
    root.add_argument("--version", action="version", version=__version__)
    sub = root.add_subparsers(dest="action", required=True)
    demo = sub.add_parser("demo", help="create a toy NPZ, encode and verify a new archive")
    demo.add_argument("directory", type=Path, help="new directory")
    for command, help_text in [
        ("plan", "calculate a layout without encoding"),
        ("pack", "compress a weight file"),
    ]:
        p = sub.add_parser(command, help=help_text)
        p.add_argument("input", type=Path, help="local .npz, .safetensors or .onnx")
        if command == "pack":
            p.add_argument("output", type=Path, help="new .fq file")
        limit = p.add_mutually_exclusive_group()
        limit.add_argument(
            "--bytes", dest="cap", type=int, help="maximum bytes including the directory"
        )
        limit.add_argument("--bpw", help="maximum bits per stored scalar, converted to whole bytes")
        p.add_argument("--fields", type=int, help="optional second limit on the number of fields")
        p.add_argument("--profile", choices=["standard", "qm41"], default="standard")
        p.add_argument("--roles", type=Path, help="JSON object of explicit tensor roles")
    for cmd, help_text in [
        ("inspect", "check the directory and show costs"),
        ("verify", "read and decode every packet"),
        ("unpack", "restore weights to NPZ, safetensors or a supplied ONNX graph"),
    ]:
        p = sub.add_parser(cmd, help=help_text)
        p.add_argument("input", type=Path)
        p.add_argument("--sha256", help="trusted SHA-256 of the entire archive")
        if cmd == "inspect":
            p.add_argument(
                "--list",
                dest="verbose",
                action="store_true",
                help="include each tensor and storage run",
            )
        if cmd == "unpack":
            p.add_argument("output", type=Path, help="new .npz, .safetensors or .onnx file")
            p.add_argument(
                "--native",
                action="store_true",
                help="NPZ only: restore original dtypes, BF16 as uint16 bits",
            )
            p.add_argument("--graph", type=Path, help="local original graph for .onnx output")
    return root


def _cap(text, n):
    try:
        x = Decimal(text)
        if not x.is_finite() or not (0 < x <= 10**12) or x.as_tuple().exponent < -30:
            raise ValueError("BPW must be positive and finite, with at most 30 decimal places")
        return int(Fraction(x) * n // 8)
    except InvalidOperation as exc:
        raise ValueError("invalid decimal BPW") from exc


def _export(a):
    suffix = a.output.suffix.lower()
    if a.graph is not None and suffix != ".onnx":
        raise ValueError("--graph is only valid for ONNX output")
    if a.native and suffix != ".npz":
        raise ValueError("--native applies to NPZ only")
    if suffix == ".npz":
        save_npz(unpack(a.input, native=a.native, expected_sha256=a.sha256), a.output)
    else:
        if suffix == ".onnx":
            if a.graph is None:
                raise ValueError("ONNX output needs --graph PATH")
            import onnx

            model = onnx.load(str(a.graph), load_external_data=False)
            out = to_onnx(model, a.input, expected_sha256=a.sha256)
            onnx.checker.check_model(out)
            buf = out.SerializeToString()
        elif suffix == ".safetensors":
            import ml_dtypes
            from safetensors.numpy import save

            with Reader(a.input, expected_sha256=a.sha256) as r:
                arrays = r.state(native=True)
                for k, (dt, _, _) in r.layout.by.items():
                    if dt == "BF16":
                        arrays[k] = arrays[k].view(ml_dtypes.bfloat16)
                buf = save(arrays)
        else:
            raise ValueError("expected .npz, .safetensors or .onnx output")
        with a.output.open("xb") as out:
            out.write(buf)
    return {"output": str(a.output), "bytes": a.output.stat().st_size}


def _run(a):
    if a.action == "demo":
        a.directory.mkdir(parents=True, exist_ok=False)
        weights = _demo()
        save_npz(weights, a.directory / "weights.npz")
        path = a.directory / "weights.fq"
        receipt = pack(weights, path)
        with Reader(path, expected_sha256=receipt["sha256"]) as r:
            r.verify()
            save_npz(r.state(), a.directory / "restored.npz")
        return dict(receipt, verified=True)
    if a.action in ("pack", "plan"):
        arrays = load_arrays(a.input)
        roles = json.loads(a.roles.read_text(encoding="utf-8-sig")) if a.roles else {}
        if not isinstance(roles, dict):
            raise ValueError("roles must be a JSON object")
        cap = a.cap if a.bpw is None else _cap(a.bpw, sum(t.size for t in arrays.values()))
        if a.action == "plan":
            return plan(arrays, roles=roles, profile=a.profile).receipt(cap, a.fields)
        return pack(arrays, a.output, cap=cap, field_cap=a.fields, roles=roles, profile=a.profile)
    if a.action == "unpack":
        return _export(a)
    with Reader(a.input, expected_sha256=a.sha256) as r:
        if a.action == "verify":
            return dict(r.verify(), verified=True)
        info = r.layout.receipt(step=r.step)
        if a.verbose:
            info["arrays"] = {
                k: {
                    "dtype": dt,
                    "shape": shape,
                    "role": d,
                    "runs": [run._asdict() for run in r.runs[k]],
                }
                for k, (dt, shape, d) in r.layout.by.items()
            }
        return info


def main(argv=None):
    a = _parser().parse_args(argv)
    try:
        result = _run(a)
    except (ValueError, OSError, ArithmeticError, ImportError, zipfile.BadZipFile) as exc:
        print(f"fq: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
