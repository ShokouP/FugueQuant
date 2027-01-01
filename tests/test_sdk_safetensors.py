"""Small local safetensors fixtures. No downloads or model execution."""

import json
import math
import struct
import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from fuguequant import Reader, bf16_bits, dumps
from fuguequant import safetensors as st


def header(body):
    if not isinstance(body, bytes):
        body = json.dumps(body, ensure_ascii=False).encode("utf-8")
    return struct.pack("<Q", len(body)) + body


def entry(a, b, dtype="U8", shape=None):
    return {"dtype": dtype, "shape": [b - a] if shape is None else shape, "data_offsets": [a, b]}


def fixtures():
    return {
        "a": np.array([-0.25, 0, 0.75], dtype="<f2"),
        "b": np.asarray(bf16_bits(np.array(-1.25))),
        "c": np.array(-7, dtype="<i4"),
        "d": np.array([2**61 + 11, -(2**53)], dtype="<i8"),
        "e": np.array([-123], dtype="i1"),
        "f": np.array([False, True]),
        "g": np.array([0, 255], dtype="u1"),
        "h": np.array([-32768], dtype="<i2"),
        "i": np.array(-2.5, dtype="<f8"),
        "标量": np.array(1.5, dtype="<f4"),
    }


class Headers(unittest.TestCase):
    def test_absolute_offsets_order_scalar(self):
        h = header(
            {"x": entry(4, 8, "F32", []), "__metadata__": {"format": "pt"}, "y": entry(0, 4)}
        )
        self.assertEqual(
            st.parse_header(h, len(h) + 8),
            {"x": ("F32", (), len(h) + 4, 4), "y": ("U8", (4,), len(h), 4)},
        )

    def test_invalid_header(self):
        good = header({"x": entry(0, 1)})
        cases = [
            (good[:7], 0),
            (good[:-1], 1),
            (good + b" ", 1),
            (good, 2),
            (good, 0),
            (header({"a": entry(1, 2)}), 2),
            (header({"a": entry(0, 2), "b": entry(1, 2)}), 2),
            (header({"a": entry(0, 1), "b": entry(2, 3)}), 3),
            (header({"x": entry(0, 1), "__metadata__": {"v": 42}}), 1),
            (header({"": entry(0, 1)}), 1),
            (header({"x": entry(0, 1, "BF16")}), 1),
            (header({"x": entry(0, 1, "U16")}), 1),
            (header({"x": entry(0, 1, shape=[True])}), 1),
            (header({"x": entry(0, 1, shape=[1] * 33)}), 1),
            (header({"x": entry(0, 0, shape=[0])}), 0),
            (header({"x": entry(False, 1)}), 1),
            (header(b'{"x":{"dtype":"I8","dtype":"U8","shape":[1],"data_offsets":[0,1]}}'), 1),
            (header(b'{"x":{},"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'), 1),
            (header(b'{"\\ud800":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}'), 1),
            (header(b"\xff"), 1),
            (struct.pack("<Q", 2**64 - 1), 0),
        ]
        for h, size in cases:
            with self.subTest(h=h), self.assertRaises(ValueError):
                st.parse_header(h, len(h) + size)

    def test_index(self):
        def index(name):
            return json.dumps({"weight_map": {"x": name}}).encode()

        ok = "model-00002-of-00005.safetensors"
        self.assertEqual(st.parse_index(index(ok)), {"x": ok})
        for name in (
            None,
            "",
            "../x.safetensors",
            "/x.safetensors",
            "x\\y.safetensors",
            "C:x.safetensors",
            "x.safetensors:alt",
            "x.json",
            "NUL.safetensors",
            "com1.aux.safetensors",
            "%2e%2e.safetensors",
            "x.safetensors?z",
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                st.parse_index(index(name))
        for blob in (
            b'{"weight_map":{}}',
            b'{"weight_map":{"x":"a.safetensors","x":"b.safetensors"}}',
            b'{"weight_map":{"x":"a.safetensors","y":"A.safetensors"}}',
            b'{"weight_map":{"x":"a.safetensors"},"weight_map":{"y":"b.safetensors"}}',
            b'{"weight_map":{"x":"a.safetensors"},"metadata":{"x":NaN}}',
        ):
            with self.subTest(blob=blob), self.assertRaises(ValueError):
                st.parse_index(blob)


class LocalIO(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_indexed_round_trip_and_receipt(self):
        dest = self.root / "out"
        state = fixtures()
        with Reader(dumps(state)) as reader:
            receipt = st.export(reader, dest, max_shard_size=8)
            expected = {key: row[:2] for key, row in reader.layout.by.items()}
        index = Path(receipt["index"])
        self.assertEqual(json.loads(json.dumps(receipt)), receipt)
        self.assertEqual(receipt["oversized"], ["d"])
        self.assertEqual(receipt["tensors"], len(state))
        self.assertEqual(receipt["shards"], len(list(dest.glob("*.safetensors"))))
        self.assertEqual(receipt["bytes"], sum(p.stat().st_size for p in dest.iterdir()))
        total = sum(a.nbytes for a in state.values())
        self.assertEqual(receipt["bytes"], total + receipt["header_bytes"] + receipt["index_bytes"])
        record = json.loads(index.read_bytes())
        self.assertEqual(record["metadata"]["total_size"], total)
        self.assertEqual(receipt["payload_bytes"], total)
        refs = record["weight_map"]
        for name in set(refs.values()):
            keys = [key for key in refs if refs[key] == name]
            self.assertTrue(keys == ["d"] or sum(state[k].nbytes for k in keys) <= 8)
        for source in (index, dest):
            with st.SafeSource(source) as src:
                src.check_stamps()
                self.assertEqual(src.specs, expected)
                for key, a in state.items():
                    data = src.read(key, 0, a.size)
                    self.assertEqual(data.shape, (a.size,))
                    self.assertTrue(data.flags.c_contiguous)
                    self.assertEqual(data.dtype, a.dtype)
                    self.assertEqual(data.tobytes(), a.tobytes())
                self.assertEqual(int(src.read("d", 1, 1)[0]), -(2**53))
                self.assertEqual(src.read("d", 2, 0).shape, (0,))
                with self.assertRaises(KeyError):
                    src.read("missing", 0, 0)
                for bad in ((True, 1), (-1, 1), (0, False), (0, 3), (3, 0), (2, -1)):
                    with self.assertRaises(ValueError):
                        src.read("d", *bad)
            src.close()
            with self.assertRaises(ValueError):
                src.read("a", 0, 1)
        with st.SafeSource(index) as src:
            index.write_bytes(index.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "source changed"):
                src.check_stamps()

    def test_chunked_single_and_source_changes(self):
        dest = self.root / "small.safetensors"
        state = {"w": np.arange(51, dtype="<f4").reshape(3, 17)}
        with (
            Reader(dumps(state)) as reader,
            patch.object(st, "_CHUNK", 7),
            patch.object(reader, "read", wraps=reader.read) as calls,
        ):
            receipt = st.export(reader, dest)
            self.assertEqual([c.args[2] for c in calls.call_args_list], [7] * 7 + [2])
            self.assertTrue(all(c.kwargs == {"native": True} for c in calls.call_args_list))
        self.assertIsNone(receipt["index"])
        self.assertEqual(receipt["bytes"], dest.stat().st_size)
        with st.SafeSource(self.root) as src:
            np.testing.assert_array_equal(src.read("w", 16, 4), np.arange(16, 20))
        with st.SafeSource(dest) as src:
            dest.write_bytes(dest.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                src.check_stamps()
            with self.assertRaises(ValueError):
                src.read("w", 0, 1)
        with self.assertRaises(ValueError):
            st.SafeSource(dest)

    def test_inventory_and_ambiguity(self):
        a, b = "a.safetensors", "b.safetensors"
        for key, name in (("x", a), ("y", b)):
            (self.root / name).write_bytes(header({key: entry(0, 1)}) + b"A")
        with self.assertRaises(ValueError):
            st.SafeSource(self.root)
        index = self.root / "abc.safetensors.index.json"
        for refs in ({"x": b}, {"x": a, "y": b, "missing": b}, {"x": a, "y": a}):
            index.write_bytes(json.dumps({"weight_map": refs}).encode())
            with self.assertRaises(ValueError):
                st.SafeSource(index)
        (self.root / "xyz.safetensors.index.json").write_bytes(index.read_bytes())
        with self.assertRaises(ValueError):
            st.SafeSource(self.root)

    def test_no_overwrite_and_rollback(self):
        dest = self.root / "out"
        path = self.root / "out.safetensors"
        with Reader(dumps(fixtures())) as reader:
            for bad in (-1, 0, False, 3.0):
                with self.assertRaises(ValueError):
                    st.export(reader, dest, max_shard_size=bad)
            with self.assertRaises(ValueError):
                st.export(reader, path, max_shard_size=1)
            with patch.object(reader, "read", side_effect=OSError("injected read failure")):
                for target in (path, dest):
                    with self.assertRaisesRegex(OSError, "injected"):
                        st.export(reader, target)
                    self.assertFalse(target.exists())
            with (
                patch.object(st, "_dump", side_effect=[b"{}", b"{}", OSError("interrupted")]),
                self.assertRaisesRegex(OSError, "interrupted"),
            ):
                st.export(reader, dest, max_shard_size=1)
            self.assertFalse(dest.exists())
            path.write_bytes(b"keep")
            dest.mkdir()
            for target in (path, dest):
                with self.assertRaises(FileExistsError):
                    st.export(reader, target)
            self.assertEqual(path.read_bytes(), b"keep")
            self.assertTrue(dest.is_dir())
        with Reader(dumps({"__metadata__": np.array(0)})) as reader, self.assertRaises(ValueError):
            st.export(reader, self.root / "bad")

    @unittest.skipUnless(find_spec("safetensors"), "install safetensors for interoperability")
    def test_external_read_and_write(self):
        from safetensors import deserialize
        from safetensors.numpy import save_file

        arrays = fixtures()
        foreign = self.root / "external.safetensors"
        save_file({k: v for k, v in arrays.items() if k != "b"}, str(foreign))
        with st.SafeSource(foreign) as src:
            for key, (_, shape) in src.specs.items():
                self.assertEqual(shape, arrays[key].shape)
                self.assertEqual(
                    src.read(key, 0, math.prod(shape)).tobytes(), arrays[key].tobytes()
                )
        values = np.linspace(-0.75, 0.5, 2048, dtype="<f4").reshape(32, 64)
        arrays["coded"] = bf16_bits(values)
        dest = self.root / "indexed"
        with Reader(dumps(arrays)) as reader:
            self.assertNotEqual(reader.layout.by["coded"][2], 0)
            st.export(reader, dest, max_shard_size=16)
            seen = {}
            for path in dest.glob("*.safetensors"):
                for key, item in deserialize(path.read_bytes()):
                    self.assertNotIn(key, seen)
                    seen[key] = item
            self.assertEqual(set(seen), set(arrays))
            for key, item in seen.items():
                dt, shape, _ = reader.layout.by[key]
                self.assertEqual((item["dtype"], tuple(item["shape"])), (dt, shape))
                self.assertEqual(bytes(item["data"]), reader.tensor(key, native=True).tobytes())
