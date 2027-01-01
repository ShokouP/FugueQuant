"""Check two trusted local FugueQuant checkouts without merging either branch.

Run from an environment with this feature branch installed and pass the SDK
checkout to --sdk. A separate interpreter imports that checkout. The two
processes exchange only temporary synthetic arrays and FQ archives.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import json
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(reader):
    return {k: sha256(reader.tensor(k).tobytes()).hexdigest() for k in reader}


def exercise_sdk(sdk, folder):
    sys.path.insert(0, str(sdk))
    import fuguequant as fq

    require(Path(fq.__file__).resolve().parents[1] == sdk, "unexpected SDK import")
    cases = json.loads((folder / "cases.json").read_text(encoding="utf8"))
    written = 0
    tensors = 0
    for name, info in cases.items():
        path = folder / (name + ".fq")
        receipt = fq.verify(path, expected_sha256=info["sha256"])
        require(receipt["verified"] and receipt["bytes"] == info["bytes"], name)
        with fq.open(path) as r:
            require(fingerprint(r) == info["decoded"], "SDK reconstruction mismatch")
            tensors += len(info["decoded"])
        if "budget" not in info:
            continue
        with np.load(folder / (name + ".npz"), allow_pickle=False) as data:
            state = dict(data)
        options = {k: info[k] for k in ("profile", "roles", "budget")}
        plan = fq.plan(state, **options)
        require(plan.actual_bytes == info["bytes"], "SDK plan mismatch")
        target = folder / ("sdk-" + name + ".fq")
        actual = fq.compress(state, target, **options)
        require(actual["bytes"] == plan.actual_bytes, "SDK size mismatch")
        written += 1
    return {
        "sdk_version": fq.__version__,
        "sdk_verified": len(cases),
        "sdk_tensors": tensors,
        "sdk_wrote": written,
    }


def compare_abi(path, backend, fq):
    """Cross-check adaptive packets with the SDK's independent C ABI 1."""
    lib = ct.CDLL(str(path.resolve(strict=True)))
    lib.fq_abi_version.argtypes = []
    lib.fq_abi_version.restype = ct.c_uint32
    require(lib.fq_abi_version() == 1, "expected the SDK packet ABI, version 1")
    ptr, size = ct.c_void_p, ct.c_size_t
    args = [ptr, size, size, ct.c_uint32, size, size, ptr]
    lib.fq_decode_f32.argtypes = args
    lib.fq_dot_f32.argtypes = [*args, ct.POINTER(ct.c_double)]
    lib.fq_decode_f32.restype = lib.fq_dot_f32.restype = ct.c_int
    rng = np.random.default_rng(121)
    w = rng.standard_normal((2, 512), dtype=np.float32)
    w[:, :32] *= 8
    x = rng.standard_normal(512, dtype=np.float32)
    worst = 0.0
    for d in (16, 32, 64, 128):
        data = fq.encode_group(w, d, backend=backend, adaptive=True)
        op = fq.bind_packets(data, d, w.shape, backend=backend)
        product = op @ x
        buf = b"odd" + data
        decoded = np.empty_like(w)
        status = lib.fq_decode_f32(buf, len(buf), 3, d, 0, w.size, decoded.ctypes.data)
        require(status == 0, f"SDK decode failed at d={d}")
        require(decoded.tobytes() == fq.decode_group(data, d).tobytes(), f"d={d} decode")
        for row in range(2):
            dot = ct.c_double()
            status = lib.fq_dot_f32(
                buf, len(buf), 3, d, row * x.size, x.size, x.ctypes.data, ct.byref(dot)
            )
            require(status == 0, f"SDK dot failed at d={d}")
            np.testing.assert_allclose(product[row], dot.value, atol=1e-4, rtol=1e-5)
            worst = max(worst, abs(float(product[row]) - dot.value))
    return {"sdk_abi": 1, "dot_products": 8, "max_abs_difference": worst}


def exercise_feature(sdk, folder, library, abi):
    import fuguequant as fq
    from fuguequant.native import Native

    backend = Native(library) if library else None
    rng = np.random.default_rng(1553)
    x = rng.standard_normal((48, 128), dtype=np.float32)
    x[:, :7] *= 6
    query = rng.standard_normal(128, dtype=np.float32)
    cases = {}
    matrices = []

    def record(name, info, **options):
        with fq.Reader(folder / (name + ".fq"), backend=backend) as r:
            cases[name] = dict(
                bytes=info["bytes"], sha256=info["sha256"], decoded=fingerprint(r), **options
            )

    for profile in ("standard", "qm41"):
        state = {
            "W": fq.bf16_bits(x),
            "Q": fq.bf16_bits(x[:31, :65]),
            "E": fq.bf16_bits(x.reshape(3, 16, 128)),
            "bias": x[0].copy(),
        }
        roles = {"W": 128 if profile == "qm41" else 32, "Q": 16, "E": 64, "bias": 0}
        options = {"profile": profile, "roles": roles}
        plan = fq.plan(state, **options)
        for t in sorted({0, plan.anchor, plan.total // 2, plan.total}):
            name = f"{profile}-{t}"
            np.savez(folder / (name + ".npz"), **state)
            limit = plan.cost(t)[0]
            receipt = fq.pack(state, folder / (name + ".fq"), cap=limit, backend=backend, **options)
            record(name, receipt, budget=limit, **options)
            matrices.append(name)
        name = profile + "-search"
        receipt = fq.pack(
            state,
            folder / (name + ".fq"),
            adaptive=True,
            weights={"W": np.linspace(1, 9, 128)},
            backend=backend,
            **options,
        )
        record(name, receipt)
        # The unmodified SDK needs no targets, scoring callbacks or extra metadata.
        inputs = folder / (name + ".fq")
        pick = {"Q": [0], "W": [0], "E": [0]}
        view = fq.refine.select(inputs, pick)
        proposal = view.with_gains(0.875 * view.gains)
        target = proposal.decode()
        choices = []
        for i, packet in enumerate(proposal.packets):
            if packet.d in (16, 32):
                move = proposal.neighbors(i, 0)
                target[move.positions] = move.values[1]
                choices.append((i, 0, 1))
        changed = fq.refine.try_moves(proposal, choices, fq.refine.Quadratic(target))
        require(changed.accepted and changed.after == 0, "edited short words")
        for kind, revised in (("gains", proposal), ("both", changed.selection)):
            key = profile + "-edit-" + kind
            path = folder / (key + ".fq")
            update = revised.write(path, gains_only=kind == "gains")
            require(update == fq.refine.verify_changes(inputs, path, pick, policy=kind), key)
            record(key, update)
    # The SDK reads the individual named components. FieldReader reassembles them.
    receipt = fq.pack_field(
        x, folder / "field.fq", layers=(128, 64, 32), outliers=5, group_size=128, backend=backend
    )
    record("field", receipt)
    (folder / "cases.json").write_text(json.dumps(cases), encoding="utf8")
    cmd = [
        sys.executable,
        "-I",
        "-B",
        "-X",
        "utf8",
        str(Path(__file__).resolve()),
        "--sdk",
        str(sdk),
        "--exchange",
        str(folder),
    ]
    report = json.loads(subprocess.check_output(cmd, cwd=folder))
    require(report["sdk_wrote"] == len(matrices), "missing SDK archive")
    for name in matrices:
        path = folder / ("sdk-" + name + ".fq")
        with fq.Reader(path, expected_sha256=cases[name]["sha256"], backend=backend) as r:
            require(path.read_bytes() == (folder / (name + ".fq")).read_bytes(), name)
            ref = r.tensor("W").astype("f8") @ query
            op = r.bind("W")
        np.testing.assert_allclose(op @ query, ref, atol=1e-4, rtol=1e-5)
    report.update(feature_version=fq.__version__, identical_archives=len(matrices))
    if abi:
        report.update(compare_abi(abi, backend, fq))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk", type=Path, required=True, help="trusted local SDK checkout")
    p.add_argument("--library", type=Path, help="trusted AVX2 library for the feature side")
    p.add_argument("--sdk-abi", type=Path, help="separate SDK packet library built from source")
    p.add_argument("--exchange", type=Path, help=argparse.SUPPRESS)
    args = p.parse_args()
    sdk = args.sdk.resolve(strict=True)
    require((sdk / "fuguequant" / "sdk.py").is_file(), "expected SDK sources")
    if args.exchange:
        result = exercise_sdk(sdk, args.exchange)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            result = exercise_feature(sdk, Path(tmp), args.library, args.sdk_abi)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
