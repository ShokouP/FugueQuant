"""Run from an installed FugueQuant SDK. Uses NumPy and temporary files only."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from fuguequant.safetensors import SafeSource


def demo():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        x = np.linspace(-1, 1, 8192, dtype="<f4").reshape(128, 64)
        blob = fq.encode(x, budget="6kB")
        restored = fq.decode(blob)
        assert restored.shape == x.shape and restored.dtype == x.dtype
        assert len(blob) <= 6000 and np.isfinite(restored).all()

        state = {"left": x, "right": x.T.copy()}
        roles = {"left": 32, "right": 32}
        plan = fq.plan(state, budget="8kB", roles=roles)
        assert plan.feasible
        out = root / "demo.fq"
        receipt = fq.compress(
            state,
            out,
            budget="8kB",
            roles=roles,
            expected_header_sha256=plan.receipt()["header_sha256"],
        )
        assert out.stat().st_size == receipt["bytes"] == plan.actual_bytes <= 8000
        audit = fq.verify(out, expected_sha256=receipt["sha256"])
        assert audit["ledger_checked"]
        target = plan.next_upgrade()
        assert target is not None
        key, i = target["name"], target["group"]
        change = plan.upgrade_threshold(key, group=i)["next"]
        assert change["additional_bytes"] == plan.additional_bytes

        details = fq.decompress(out, root / "shards", max_shard_size="40kB")
        with fq.open(out) as r, SafeSource(root / "shards") as shards:
            span = r.locate(key, group=i)
            assert span["offset"] == plan.locate(key, group=i)["offset"]
            group = r.read_group(key, group=i, native=True)
            assert group.tobytes() == shards.read(key, span["pos"], span["n"]).tobytes()
            for name in r.keys():
                y = r.tensor(name, native=True)
                assert y.tobytes() == shards.read(name, 0, y.size).tobytes()
        return {
            "sdk": fq.__sdk_version__,
            "array_bytes": len(blob),
            "array_rmse": float(np.sqrt(np.mean((restored - x) ** 2))),
            "budget_bytes": 8000,
            "planned_bytes": plan.actual_bytes,
            "file_bytes": receipt["bytes"],
            "remaining_bytes": plan.remaining_bytes,
            "additional_bytes": plan.additional_bytes,
            "next_change": [key, i, change["old_d"], change["new_d"]],
            "verified": audit["verified"],
            "shards": details["shards"],
        }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))
