"""Offline packet vectors and end-to-end invariants. No checkpoints required."""

import io
import json
import os
import struct
import unittest
import zipfile
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from fuguequant.__main__ import _cap, _demo
from fuguequant.adapters import load_arrays, save_npz
from fuguequant.layout import MAX_HEADER, settings, split

# Golden digests of a synthetic 1,024-number ramp from the original CPU kernels.
# Each tuple gives encoded bytes, SHA-256 of the payload and SHA-256 of FP32 output.
GOLD = {
    16: (
        1032,
        "4e385799f3c72f5f05acb7690fa411bebc46e2d884d1cac24498dc0bbf3b7f06",
        "007aaa4f95d9d8305e31c4b09b1daa9fa35c66606cfbafcc91d00982edf5f5b8",
    ),
    32: (
        520,
        "11d2419dbb666e27609c64698d6c5cafc4165e231de2fa20ca96fe090276c247",
        "0560ec3af6b3a3584a0d70c1ce0591c74cd4ab6e5601f05f751da84a07a12f2a",
    ),
    64: (
        258,
        "5eb6d34e7ebfb1629ea612ce5ceb7d9254c46074986bdc263f8bf9a1439023a7",
        "ba57d4ac1486acf31f6c5898dbc29ae05efe7f2f3b1d1737a949b1c62b76271f",
    ),
    128: (
        144,
        "26e9897ec0d84a9d69310ce5c7d75090f1394fbe50853ab17597da9933020c85",
        "a2ad7ab80a8238701cfb8cc92a41ee1724758be13fc501097de694c0f5d19e9d",
    ),
}


def ramp():
    return ((np.arange(1024, dtype=np.int64) * 83 + 17) % 509 - 254).astype("f4") / np.float32(128)


def expert_example():
    rng = np.random.default_rng(747)
    return {
        "attn.k_proj.weight": fq.bf16_bits(rng.standard_normal((4, 512))),
        "out.weight": fq.bf16_bits(rng.standard_normal((3, 1024))),
        "expert_stack": fq.bf16_bits(rng.standard_normal((3, 32, 64))),
        "phrase": fq.bf16_bits(rng.standard_normal((11, 128))),
        "ticks": np.array([2**52 + 5, -(2**51) - 1], dtype="<i8"),
    }, {"expert_stack": 64, "phrase": 128}


class Packets(unittest.TestCase):
    def test_golden(self):
        for d, (cost, h, g) in GOLD.items():
            with self.subTest(d=d):
                raw = fq.encode_group(ramp(), d)
                self.assertEqual((len(raw), sha256(raw).hexdigest()), (cost, h))
                values = fq.decode_group(raw, d)
                self.assertEqual(sha256(values.astype("<f4").tobytes()).hexdigest(), g)
                self.assertEqual(fq.encode_group(fq.bf16_bits(ramp()), d), raw)

    def test_zero_and_reserved(self):
        for d in GOLD:
            z = fq.encode_group(np.zeros(1024, "f4"), d)
            self.assertTrue((fq.decode_group(z, d) == 0).all())
            q = int(settings("qm41")[str(d)]["q"])
            for bad in [
                q.to_bytes(16, "little") + z[16:],
                b"\xff" * 16 + z[16:],
                z[:-2] + struct.pack("<e", -1),
                z[:-2] + struct.pack("<e", float("nan")),
                z[1:],
            ]:
                with self.assertRaises(ValueError):
                    fq.decode_group(bad, d)

    def test_bf16(self):
        bits = np.arange(65536, dtype="<u2")
        finite = bits[(bits & 0x7F80) != 0x7F80]
        np.testing.assert_array_equal(fq.bf16_bits(fq.bf16_float(finite)), finite)
        halfway = np.array([0x3F808000, 0x3F818000, 0xBF808000], dtype="<u4").view("<f4")
        np.testing.assert_array_equal(fq.bf16_bits(halfway), [0x3F80, 0x3F82, 0xBF80])
        for v in [np.inf, np.nan, -np.inf]:
            with self.assertRaises((ValueError, ArithmeticError)):
                fq.bf16_bits([v])

    @unittest.skipUnless(os.environ.get("FQ_TEST_LIBRARY"), "optional local CPU backend")
    def test_compiled(self):
        from fuguequant.native import Native

        lib = Native(os.environ["FQ_TEST_LIBRARY"])
        books = settings("qm41")
        for d in GOLD:
            groups = [
                ramp(),
                np.zeros(1024, "f4"),
                np.random.default_rng(345).standard_normal(1024).astype("f4"),
            ]
            bits = fq.bf16_bits(np.concatenate(groups)).tobytes()
            compressed = lib.encode(bits, d, books)
            self.assertEqual(compressed, b"".join(fq.encode_group(row, d) for row in groups))
            expected = np.concatenate(
                [fq.decode_group(fq.encode_group(row, d), d) for row in groups]
            )
            np.testing.assert_array_equal(
                lib.decode(compressed, d, books).view("<u4"), expected.view("<u4")
            )
        state, roles = expert_example()
        raw = fq.dumps(state, profile="qm41", roles=roles, backend=lib)
        with fq.Reader(raw, backend=lib) as rw, fq.Reader(raw) as rr:
            self.assertEqual(rw.verify(), rr.verify())
            for k in rr:
                self.assertEqual(rw.tensor(k).tobytes(), rr.tensor(k).tobytes())


class LayoutChecks(unittest.TestCase):
    def test_all_steps(self):
        a, roles = expert_example()
        for layout in (fq.plan(_demo()), fq.plan(a, roles=roles, profile="qm41")):
            expected = layout.lo
            for step in range(layout.total + 1):
                cost, fields = layout.cost(step)
                self.assertEqual(layout.pick(cost), step)
                self.assertEqual(layout.pick(field_cap=fields), step)
                self.assertEqual(layout.pick(cost, fields), step)
                rec = layout.receipt(cost)
                self.assertEqual(sum(rec["split"].values()), cost)
                if step:
                    self.assertIn(cost - expected[0], (114, 262, 512))
                    self.assertEqual(layout.pick(cost - 1), step - 1)
                    self.assertEqual(layout.pick(cost, fields - 1), step - 1)
                expected = cost, fields
            with self.assertRaises(ValueError):
                layout.pick(layout.lo[0] - 1)
            with self.assertRaises(ValueError):
                layout.pick(field_cap=layout.lo[1] - 1)
            with self.assertRaises(ValueError):
                layout.pick(True)

    def test_nested(self):
        for counts in ([], [0, 0], [1, 2, 3], [2, 3, 0, 4, 29, 1, 1, 19, 6]):
            prev = [0] * len(counts)
            for k in range(sum(counts) + 1):
                alloc = split(counts, k)
                self.assertEqual(sum(alloc), k)
                self.assertTrue(all(a <= b <= c for a, b, c in zip(prev, alloc, counts)))
                prev = alloc

    def test_bpw(self):
        self.assertEqual(_cap("4.5", 127), 71)
        self.assertEqual(_cap("2.99999999999999999999", 8), 2)
        for bad in ("nan", "-1", "infinity", "1e-100000", "1e10000"):
            with self.assertRaises(ValueError):
                _cap(bad, 128)

    def test_roles_and_tails(self):
        a = np.arange(1452, dtype="<f4").reshape(12, 121) / 512
        small = a[:10]
        w = {
            "q.attention.self.key.weight": a,
            "q.attention.self.value_proj.weight": a,
            "one.SelfAttention.v.weight": a,
            "conv.weight": a.reshape(3, 4, 11, 11),
            "small": small,
        }
        l = fq.plan(w)
        for k, (_, _, d) in l.by.items():
            self.assertEqual(d, 0 if k == "small" else 32 if k == "conv.weight" else 16)
        for s in (0, l.anchor, l.total):
            with fq.Reader(fq.dumps(w, cap=l.cost(s)[0])) as r:
                self.assertEqual(r.verify()["step"], s)
                for k, x in w.items():
                    self.assertEqual(r.tensor(k).shape, x.shape)
                    self.assertEqual(
                        r.read(k, 1022, 147).tobytes(), r.tensor(k).ravel()[1022:1169].tobytes()
                    )
                self.assertEqual(r.tensor("small").tobytes(), small.tobytes())

    def test_canonical_and_cap(self):
        w = _demo()
        raw = fq.dumps(w)
        self.assertEqual(
            sha256(raw).hexdigest(),
            "8a1c9fd93ff8d5c24ffcb1a253d5351da8fc96f335d6c0d56d81a18f59e43e83",
        )
        self.assertEqual(raw, fq.dumps(dict(reversed(list(w.items())))))
        self.assertEqual(raw[:8], b"EPATM01\n")
        budgeted = fq.dumps(w, cap=10000)
        self.assertEqual((budgeted[:4], len(budgeted)), (b"EMB2", 9786))
        with fq.Reader(budgeted) as r:
            rec = r.verify()
            self.assertEqual(rec["next_bytes"], 10298)
            self.assertEqual(rec["fields"], 3223)
            self.assertEqual(r.tensor("step").shape, ())

    def test_expert_crossing(self):
        a, roles = expert_example()
        opts = {"roles": roles, "profile": "qm41"}
        layout = fq.plan(a, **opts)
        for step in [0, layout.anchor, layout.anchor + 2, layout.total]:
            raw = fq.dumps(a, cap=layout.cost(step)[0], **opts)
            self.assertEqual(raw[:4], b"QM41")
            with fq.Reader(raw) as r:
                self.assertEqual(r.verify()["step"], step)
                self.assertEqual(r.tensor("ticks").tobytes(), a["ticks"].tobytes())
                self.assertEqual(r.tensor("phrase", native=True).dtype, np.dtype("<u2"))
                self.assertEqual(r.read("phrase", 1408, 0).size, 0)
                np.testing.assert_array_equal(
                    r.read("expert_stack", 2011, 2150), r.tensor("expert_stack").ravel()[2011:4161]
                )
                for start, n in [(1, 6144), (-1, 10), (0, -1), (True, 4)]:
                    with self.assertRaises(ValueError):
                        r.read("expert_stack", start, n)


class FileChecks(unittest.TestCase):
    def test_headers_and_digests(self):
        raw = fq.dumps(_demo())
        n = struct.unpack_from("<Q", raw, 8)[0]
        config = json.loads(raw[16 : 16 + n])
        bads = [
            b"",
            raw[:-1],
            raw + b"\0",
            b"junk" + raw[4:],
            raw[:8] + struct.pack("<Q", MAX_HEADER + 1),
            b"EMB2" + struct.pack("<I", 0xFFFFFFFF) + raw[8:],
        ]
        for which in ("name", "dtype", "scale", "offset", "shape", "step"):
            a = json.loads(json.dumps(config))
            if which == "name":
                a["arrays"][1][0] = a["arrays"][0][0]
            if which == "dtype":
                a["arrays"][1][1] = "X"
            if which == "scale":
                a["settings"]["16"]["chart"][1] = 7.0
            if which == "offset":
                a["arrays"][0][4] = 1
            if which == "shape":
                a["arrays"][0][2] = [True]
            if which == "step":
                a["format"] = True
            h = json.dumps(a, sort_keys=True, separators=(",", ":")).encode()
            bads.append(raw[:8] + struct.pack("<Q", len(h)) + h + raw[16 + n :])
        for bad in bads:
            with self.assertRaises(ValueError):
                fq.Reader(bad)
        with self.assertRaises(ValueError):
            fq.Reader(raw, expected_sha256="0" * 64)
        # An otherwise valid one-byte change requires a trusted external digest.
        other = raw[:-1] + bytes([raw[-1] ^ 1])
        with self.assertRaises(ValueError):
            fq.Reader(other, expected_sha256=sha256(raw).hexdigest())

    def test_dtype_preservation(self):
        a = {
            "x" + str(i): np.array([1, 0, 1], dtype=t)
            for i, t in enumerate(("i1", "<i2", "<i4", "<i8", "u1", "?", "f2", "f4", "f8", "<u2"))
        }
        a["中文"] = np.array([0x3F80, 0x4000], dtype="<u2")
        raw = fq.dumps(a)
        b = fq.unpack(raw, native=True)
        for k, value in a.items():
            self.assertEqual((value.tobytes(), value.dtype), (b[k].tobytes(), b[k].dtype))
        np.testing.assert_array_equal(fq.unpack(raw)["中文"], [1.0, 2.0])
        with self.assertRaises(ValueError):
            fq.dumps(a, roles={"missing": 32})
        with self.assertRaises(ValueError):
            fq.dumps(a, roles={"x0": 32})

    def test_no_overwrite_or_partial(self):
        with TemporaryDirectory() as d:
            target = Path(d) / "x.fq"
            for bad in (
                np.full((3, 512), np.nan),
                np.array([], dtype="<i8"),
                np.zeros(2, dtype=object),
            ):
                with self.assertRaises((ArithmeticError, ValueError)):
                    fq.pack({"w": bad}, target)
                self.assertFalse(target.exists())
            h = fq.pack(_demo(), target)
            with self.assertRaises(FileExistsError):
                fq.pack(_demo(), target)
            self.assertEqual(sha256(target.read_bytes()).hexdigest(), h["sha256"])

    def test_npz(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "toy.npz"
            weights = {
                "file": np.ones(1),
                "model/linear": np.ones((2, 3)),
                "allow_pickle": np.zeros(2),
            }
            save_npz(weights, p)
            self.assertEqual(list(load_arrays(p)), list(weights))
            with self.assertRaises(ValueError):
                save_npz({"../bad": np.zeros(4)}, p.with_suffix(".tmp"))
            obj = Path(d) / "bad.npz"
            np.savez(obj, objects=np.array([object()], dtype=object))
            with self.assertRaises(ValueError):
                load_arrays(obj)
            z = Path(d) / "unsafe.npz"
            with zipfile.ZipFile(z, "w") as archive:
                archive.writestr("../tensor.npy", io.BytesIO().getvalue())
            with self.assertRaises(ValueError):
                load_arrays(z)
