"""Integration and regression cases for the public SDK. Entirely offline."""

import contextlib
import io
import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import fuguequant as fq
from fuguequant.__main__ import _demo, main
from fuguequant.adapters import save_npz
from fuguequant.core import write_archive
from fuguequant.numpy import ArraySource


def command(*args, status=0):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(map(str, args)))
    if code != status:
        raise AssertionError((args, code, err.getvalue(), out.getvalue()))
    return json.loads(out.getvalue()) if out.getvalue() else err.getvalue()


class ArrayTests(unittest.TestCase):
    def test_direct_signals(self):
        x = np.linspace(-2, 2, 3 * 41 * 23).reshape(3, 41, 23)
        for a in (
            x,
            x.astype("f2"),
            x.astype(">f4"),
            x.T,
            x.ravel()[::-1],
            np.array(-3.5),
            np.array([0.0, -0.0], dtype="f2"),
        ):
            with self.subTest(shape=a.shape, dtype=a.dtype):
                plan = fq.plan(a, "10kB")
                self.assertEqual(plan.source_bytes, a.nbytes)
                packed = fq.encode(a, budget="10kB")
                self.assertEqual(len(packed), plan.actual_bytes)
                self.assertEqual(fq.verify(packed)["sha256"], sha256(packed).hexdigest())
                restored = fq.numpy.decode(packed)
                self.assertEqual(restored.shape, a.shape)
                self.assertEqual(restored.dtype, a.dtype.newbyteorder("<"))
                if a.size < 1024:
                    self.assertEqual(a.tobytes(), restored.tobytes())
                else:
                    # Sanity check for this particular signal, no general error claim.
                    self.assertLess(np.mean((restored - a) ** 2), 0.05)

    def test_f64_raw_override_is_lossless(self):
        x = np.full(1024, 1.0 + 2**-40, dtype="<f8")
        p = fq.plan(x, budget="100kB")
        self.assertEqual((p.source_bytes, p.storage_view_bytes), (8192, 4096))
        with TemporaryDirectory() as folder:
            for index, name in enumerate(("array", "array.f64")):
                path = Path(folder) / f"{index}.fq"
                rec = fq.compress(x, path, roles={name: 0})
                self.assertEqual(rec["source_bytes"], x.nbytes)
                self.assertEqual(rec["split"]["raw"], x.nbytes)
                self.assertEqual(fq.decode(path).tobytes(), x.tobytes())

    def test_short_half_extremes(self):
        x = np.zeros(1024, "<f2")
        x[:4] = 65504
        legacy = fq.dumps({"array": x}, roles={"array": 32})
        with self.assertRaisesRegex(ValueError, "overflows FP16"):
            fq.verify(legacy)
        with self.assertRaisesRegex(ValueError, "overflows FP16"):
            fq.encode(x)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "x.fq"
            with self.assertRaisesRegex(ValueError, "overflows FP16"):
                fq.compress(x, path)
            self.assertFalse(path.exists())
            fq.compress(x, path, roles={"array": 0})
            np.testing.assert_array_equal(fq.decode(path), x)

    def test_rejections(self):
        for x in (
            np.empty(0),
            np.arange(50),
            np.zeros(3, "c8"),
            np.zeros(2, object),
            np.array(np.nan),
            np.array(np.inf),
            np.ones(1024) * 1e90,
        ):
            with self.assertRaises((ValueError, ArithmeticError)):
                fq.encode(x)
        with self.assertRaisesRegex(ValueError, "one tensor"):
            fq.decode(fq.dumps(_demo()))
        with self.assertRaisesRegex(ValueError, "infeasible"):
            fq.encode(np.zeros(4096), 64)

    def test_exact_legacy_equivalence(self):
        w = _demo()
        self.assertIsInstance(fq.plan(w), fq.Layout)
        self.assertIsInstance(fq.plan(w, budget=None), fq.Plan)
        with TemporaryDirectory() as folder:
            for i, (b, f) in enumerate(((None, None), (10000, None), (10000, 3100), (None, 3110))):
                target = Path(folder) / f"test-{i}.fq"
                p = fq.plan(w, budget=b, field_cap=f)
                self.assertTrue(p.feasible)
                rec = fq.compress(
                    w,
                    output=target,
                    budget=b,
                    field_cap=f,
                    expected_header_sha256=p.receipt()["header_sha256"],
                )
                self.assertEqual(fq.dumps(w, cap=b, field_cap=f), target.read_bytes())
                self.assertEqual(fq.verify(target)["sha256"], rec["sha256"])
                self.assertEqual(rec["bytes"], p.actual_bytes)

    def test_failed_output_and_late_change(self):
        state = _demo()
        with TemporaryDirectory() as folder:
            out = Path(folder) / "x.fq"
            p = fq.plan(state, budget=1)
            self.assertFalse(p.feasible)
            self.assertGreater(p.receipt()["shortfall_bytes"], 0)
            with self.assertRaisesRegex(ValueError, "infeasible"):
                fq.compress(state, out, budget=1)
            with self.assertRaisesRegex(ValueError, "header"):
                fq.compress(state, out, expected_header_sha256="0" * 64)
            self.assertFalse(out.exists())
            state["layer.out.weight"][-1, -1] = np.nan
            with self.assertRaises(ValueError):
                fq.compress(state, out)
            self.assertFalse(out.exists())
            out.write_bytes(b"original")
            with self.assertRaises(FileExistsError):
                fq.compress(state, out)
            self.assertEqual(out.read_bytes(), b"original")

    def test_limited_reader_request(self):
        class Checked(ArraySource):
            def read(self, name, start, count):
                sizes.append(count)
                return super().read(name, start, count)

        sizes = []
        source = Checked({"ints": np.arange(262147, dtype="i2")})
        plan = fq.plan_specs(source.specs, budget="1MB")
        buf = io.BytesIO()
        write_archive(source, plan, buf)
        self.assertEqual(sizes, [262144, 3])
        self.assertEqual(buf.getvalue(), fq.dumps({"ints": source.arrays["ints"][1]}))

    def test_local_input_never_contacts_hub(self):
        with patch("fuguequant.sdk.HubSource.__init__", side_effect=AssertionError):
            for path in (Path("local/not-there"), "local/missing.safetensors", "./local", "q.bin"):
                with self.assertRaises((ValueError, FileNotFoundError)):
                    fq.plan(path, "200MB")


class ArchiveChecks(unittest.TestCase):
    def test_stored_versus_planned_location(self):
        x = np.zeros(2048, "<f4")
        raw = fq.encode(x, budget=fq.plan(x).minimum_bytes)
        with fq.open(raw) as reader:
            physical = reader.locate("array", 1)
            projected = fq.plan(reader, "1MB").locate("array", 1)
            self.assertTrue(projected["hypothetical"])
            self.assertEqual(projected["stored_bytes"], len(raw))
            self.assertLessEqual(physical["offset"] + physical["size"], len(raw))
            self.assertFalse(fq.plan(reader).receipt()["hypothetical"])
            self.assertGreater(projected["offset"], len(raw))

    def test_all_rates_and_tails(self):
        from tests.test_archive import expert_example

        w, roles = expert_example()
        layout = fq.plan(w, roles=roles, profile="qm41")
        for step in (0, layout.anchor, layout.total // 2, layout.total):
            encoded = fq.dumps(w, roles=roles, profile="qm41", cap=layout.cost(step)[0])
            report = fq.verify(encoded)
            self.assertEqual(report["bytes"], len(encoded))
            self.assertEqual(report["fields"], layout.cost(step)[1])
            with fq.open(encoded) as r:
                for key in r:
                    for native in (False, True):
                        flat = r.tensor(key, native=native).ravel()
                        for i in range(0, flat.size, 1024):
                            group = i // 1024
                            loc = r.locate(key, group)
                            data = encoded[loc["offset"] : loc["offset"] + loc["size"]]
                            self.assertEqual(r.group_bytes(key, group), data)
                            got = r.read_group(
                                key, group, native=native, expected_sha256=sha256(data).hexdigest()
                            )
                            self.assertEqual(got.tobytes(), flat[i : i + 1024].tobytes())
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    r.read_group("out.weight", expected_sha256="0" * 64)

    def test_expert_names(self):
        name = "model.language_model.layers.12.mlp.experts.down_proj"
        parts = {
            name: np.arange(4096, dtype="<f4").reshape(2, 32, 64) / 1000,
            "layers.12.mlp.experts.1.w1": np.eye(4, dtype="<f4"),
            "layers.12.mlp.experts.0.w1": np.ones((4, 4), dtype="<f4"),
            "layers.2.mlp.experts.1.w1": np.zeros((7, 4), dtype="<f4"),
        }
        with fq.open(fq.dumps(parts)) as reader:
            picked = reader.read_expert(layer=12, expert=1)
            self.assertEqual(set(picked), {name, "layers.12.mlp.experts.1.w1"})
            np.testing.assert_array_equal(picked[name], reader.tensor(name)[1])
            with self.assertRaises(KeyError):
                reader.read_expert(layer=0, expert=0)
            with self.assertRaises(ValueError):
                reader.expert_tensor(name, -1)

    def test_file_digest_and_ledger(self):
        data = fq.dumps(_demo())
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            fq.verify(data, expected_sha256="0" * 64)
        self.assertFalse(fq.inspect(data)["verified"])
        with self.assertRaisesRegex(ValueError, "size"):
            fq.verify(data[:-1])
        with fq.open(data) as r:
            pos = r.locate("layer.k_proj.weight")["offset"]
        broken = data[:pos] + b"\xff" * 16 + data[pos + 16 :]
        self.assertTrue(fq.inspect(broken)["ledger_checked"])
        with self.assertRaises(ValueError):
            fq.verify(broken)


class CLITests(unittest.TestCase):
    def test_plan_encode_read_commands(self):
        with TemporaryDirectory() as folder:
            dest = Path(folder)
            p, archive = dest / "weights.npz", dest / "model.fq"
            save_npz(_demo(), p)
            rec = command("plan", p, "--budget", "10kB", "--next")
            self.assertEqual(rec["next_upgrade"]["next"]["additional_bytes"], 298)
            self.assertEqual(rec["actual_bytes"], 9786)
            self.assertFalse(command("plan", p, "--budget", 0, status=2)["feasible"])
            self.assertIn(
                "infeasible", command("compress", p, "--budget", 1, "-o", archive, status=2)
            )
            self.assertFalse(archive.exists())
            out = command(
                "compress",
                p,
                "--budget",
                "10kB",
                "-o",
                archive,
                "--header-sha256",
                rec["header_sha256"],
            )
            self.assertEqual(out["bytes"], 9786)
            query = rec["next_upgrade"]
            for mode in ("locate", "threshold"):
                info = command(mode, archive, query["name"], "--group", query["group"])
                self.assertEqual(info["offset"], query["offset"])
            self.assertIn(
                "hypothetical",
                command("locate", archive, query["name"], "--budget", "1MB", status=2),
            )
            self.assertEqual(command("next", archive)["next_upgrade"]["name"], query["name"])
            self.assertEqual(command("inspect", archive)["bytes"], 9786)
            self.assertTrue(command("verify", archive, "--sha256", out["sha256"])["verified"])
            shards = dest / "shards"
            data = command("decompress", archive, "-o", shards, "--max-shard-size", "17KiB")
            self.assertGreater(data["shards"], 1)
            self.assertEqual(
                command("plan", shards, "--bytes", 10000)["header_sha256"], rec["header_sha256"]
            )

    def test_npy_round_trip(self):
        with TemporaryDirectory() as folder:
            d = Path(folder)
            x = np.linspace(-1, 1, 4096).reshape(4, 4, 256)
            np.save(d / "signal.npy", x)
            command("compress", d / "signal.npy", "-o", d / "signal.fq", "--budget", 5000)
            command("decompress", d / "signal.fq", "-o", d / "out.npy")
            y = np.load(d / "out.npy", allow_pickle=False)
            self.assertEqual(y.tobytes(), fq.decode(fq.encode(x, 5000)).tobytes())
