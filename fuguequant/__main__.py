"""Local command-line interface for FugueQuant."""

import argparse
import json
import sys
import zipfile
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import numpy as np

from . import FieldReader, Reader, __version__, pack, pack_field, physics, plan, plan_field, unpack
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


def _library(p):
    p.add_argument("--library", type=Path, help="trusted local CPU library built from source")


def _search(p, *, field=False):
    _library(p)
    p.add_argument(
        "--adaptive", action="store_true", help="try extra scales on concentrated packets"
    )
    p.add_argument(
        "--weights", type=Path, help="error weights as " + ("NPY" if field else "named NPZ arrays")
    )
    p.add_argument("--metric", choices=("squared", "absolute"), default="squared")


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
            _search(p)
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
        if cmd != "inspect":
            _library(p)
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
    p = sub.add_parser("matvec", help="stream a compressed matrix times a vector")
    p.add_argument("input", type=Path)
    p.add_argument("key", help="name of matrix or expert stack")
    p.add_argument("vector", type=Path, help="one-dimensional real .npy")
    p.add_argument("output", type=Path, help="new .npy")
    p.add_argument("--expert", type=int, help="zero-based expert number")
    p.add_argument(
        "--rows", type=int, nargs=2, metavar=("START", "STOP"), help="row slice [start, stop)"
    )
    p.add_argument("--sha256")
    _library(p)
    for name, text in (
        ("field-plan", "account for a progressive .npy field"),
        ("field-pack", "encode a progressive .npy field"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("input", type=Path)
        if name == "field-pack":
            p.add_argument("output", type=Path)
            _search(p, field=True)
        p.add_argument("--layers", type=int, choices=(16, 32, 64, 128), nargs="+", default=[64])
        p.add_argument("--group-size", type=int, help="extra gain per this many positions")
        group = p.add_mutually_exclusive_group()
        group.add_argument("--outliers", type=int, default=0, help="protect K largest magnitudes")
        group.add_argument("--mask", type=Path, help="Boolean .npy with positions to protect")
        p.add_argument("--bytes", dest="cap", type=int)
        p.add_argument("--fields", dest="field_cap", type=int)
    p = sub.add_parser("field-read", help="reconstruct a prefix into a new .npy")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--sha256")
    p.add_argument("--layers", type=int, help="number of layers to read (default all)")
    p.add_argument("--lower", type=float)
    p.add_argument("--upper", type=float)
    p.add_argument("--sum", type=float, help="target global sum")
    p.add_argument("--symmetric", action="store_true")
    p.add_argument(
        "--divergence-free",
        type=float,
        nargs="+",
        metavar="SPACING",
        help="periodic vector field, one spacing or one per spatial axis",
    )
    p.add_argument("--atol", type=float, default=1e-9)
    p.add_argument("--max-iter", type=int, default=128)
    _library(p)
    p = sub.add_parser("field-prefix", help="copy a standalone prefix without re-encoding")
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path, help="new .fq")
    p.add_argument("--layers", type=int, required=True)
    p.add_argument("--sha256")
    p = sub.add_parser("field-matvec", help="stream a matrix field with gains and sparse values")
    p.add_argument("input", type=Path)
    p.add_argument("vector", type=Path, help="one-dimensional real .npy")
    p.add_argument("output", type=Path, help="new .npy")
    p.add_argument("--layers", type=int)
    p.add_argument("--sha256")
    _library(p)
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
        save_npz(
            unpack(a.input, native=a.native, expected_sha256=a.sha256, backend=a.backend), a.output
        )
    else:
        if suffix == ".onnx":
            if a.graph is None:
                raise ValueError("ONNX output needs --graph PATH")
            import onnx

            model = onnx.load(str(a.graph), load_external_data=False)
            out = to_onnx(model, a.input, expected_sha256=a.sha256, backend=a.backend)
            onnx.checker.check_model(out)
            buf = out.SerializeToString()
        elif suffix == ".safetensors":
            import ml_dtypes
            from safetensors.numpy import save

            with Reader(a.input, expected_sha256=a.sha256, backend=a.backend) as r:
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


def _array(path):
    with path.open("rb") as f:
        x = np.lib.format.read_array(f, allow_pickle=False)
        if f.read(1):
            raise ValueError("trailing NPY data")
        return x


def _save(path, values):
    f = path.open("xb")
    try:
        with f:
            np.lib.format.write_array(f, values, allow_pickle=False)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return {"output": str(path), "bytes": path.stat().st_size, "shape": list(values.shape)}


def _search_options(a):
    weights = None
    if a.weights:
        weights = _array(a.weights) if a.action == "field-pack" else load_arrays(a.weights)
    return {
        "adaptive": a.adaptive,
        "backend": a.backend,
        "weights": weights,
        "metric": None if a.metric == "squared" else lambda x, y: np.abs(x - y),
    }


def _run(a):
    a.backend = None
    if getattr(a, "library", None):
        from .native import Native

        a.backend = Native(a.library)
    if a.action == "matvec":
        with Reader(a.input, expected_sha256=a.sha256, backend=a.backend) as reader:
            rows = None if a.rows is None else slice(*a.rows)
            y = reader.matvec(a.key, _array(a.vector), expert=a.expert, rows=rows)
        return _save(a.output, y)
    if a.action in ("field-plan", "field-pack"):
        x = _array(a.input)
        options = {
            "layers": a.layers,
            "group_size": a.group_size,
            "cap": a.cap,
            "field_cap": a.field_cap,
            "outliers": _array(a.mask) if a.mask else a.outliers,
        }
        if a.action == "field-plan":
            return plan_field(x, **options)
        return pack_field(x, a.output, **options, **_search_options(a))
    if a.action == "field-read":
        checks = []
        if a.lower is not None or a.upper is not None:
            checks.append(
                physics.bounds(
                    -np.inf if a.lower is None else a.lower, np.inf if a.upper is None else a.upper
                )
            )
        if a.sum is not None:
            checks.append(physics.conserve(a.sum))
        if a.symmetric:
            checks.append(physics.symmetry())
        if a.divergence_free is not None:
            checks.append(physics.divergence_free(a.divergence_free))
        with FieldReader(a.input, backend=a.backend, expected_sha256=a.sha256) as field:
            y = field.read(a.layers, constraints=checks or None, atol=a.atol, max_iter=a.max_iter)
        return _save(a.output, y)
    if a.action == "field-prefix":
        with FieldReader(a.input, expected_sha256=a.sha256) as field:
            return field.write_prefix(a.output, a.layers)
    if a.action == "field-matvec":
        with FieldReader(a.input, backend=a.backend, expected_sha256=a.sha256) as field:
            y = field.matvec(_array(a.vector), layers=a.layers)
        return _save(a.output, y)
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
        return pack(
            arrays,
            a.output,
            cap=cap,
            field_cap=a.fields,
            roles=roles,
            profile=a.profile,
            **_search_options(a),
        )
    if a.action == "unpack":
        return _export(a)
    with Reader(a.input, expected_sha256=a.sha256, backend=a.backend) as r:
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
    except (
        ValueError,
        KeyError,
        OSError,
        EOFError,
        ArithmeticError,
        ImportError,
        zipfile.BadZipFile,
    ) as exc:
        print(f"fq: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
