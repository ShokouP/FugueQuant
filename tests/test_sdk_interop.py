"""Public SDK workflows over tiny, offline, single-threaded HTTP fixtures."""

import json
import unittest
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import fuguequant as fq
from tests import test_sdk_hub as loop

_A = "a.counter"
_B = "b.bias"
_K = "c.k_proj.weight"
_W = "d.ffn.weight"
_Z = "z.raw"
_ONE = "model-00001-of-00002.safetensors"
_TWO = "model-00002-of-00002.safetensors"


def _weights():
    return {
        _A: ("I32", np.array(-17, "<i4")),
        _B: ("F32", np.array([0.75, -0.25], "<f4")),
        _K: ("BF16", fq.bf16_bits(np.linspace(-1, 1, 1320, dtype="<f4").reshape(33, 40))),
        _W: ("F16", np.linspace(-0.7, 0.9, 2048, dtype="<f2").reshape(32, 64)),
        _Z: ("I16", np.array([100, -500], "<i2")),
    }


def _digest(data):
    return sha256(data).hexdigest()


def _span(start, size):
    return f"bytes={start}-{start + size - 1}"


class InteropTests(unittest.TestCase):
    # Share only the synchronous HTTP transport, without inheriting its unit tests.
    reply = loop.HubTests.reply
    info = loop.HubTests.info

    def setUp(self):
        loop.HubTests.setUp(self)
        root = Path(__file__).resolve().parents[1] / "work" / "temp"
        root.mkdir(parents=True, exist_ok=True)
        tmp = TemporaryDirectory(prefix="interop-", dir=root)
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.archive = self.tmp / "sample.fq"
        self.dest = self.tmp / "restored"
        self.weights = _weights()
        self.arrays = {k: a for k, (_, a) in self.weights.items()}
        self.specs = {k: (label, a.shape) for k, (label, a) in self.weights.items()}
        self.refs = {}
        self.files = {}
        # Lexical traversal returns to shard one. Within it the first tensor
        # visited by the encoder comes last on disk.
        for shard, keys in [(_ONE, [_B, _Z, _A]), (_TWO, [_K, _W])]:
            self.files[shard] = loop._safe([(key, *self.weights[key]) for key in keys])
            self.refs.update(dict.fromkeys(keys, shard))
        self.files[loop.INDEX] = loop._json({"weight_map": self.refs})
        self.source_size = sum(a.nbytes for a in self.arrays.values())
        # Three complete groups start at 258 B. K has 296 tail values in two
        # d16 packets. Upgrade just its first group, for 520 - 258 extra bytes.
        header = fq.plan_specs(self.specs).receipt()["header_bytes"]
        self.minimum = header + 3 * 258 + 2 * 258 + 16
        self.budget = self.minimum + 262 + 7

    def _check_metadata_only(self):
        ranges = []
        for name in [_ONE, _TWO]:
            prefix = loop._prefix(self.files[name])
            ranges.extend(
                [(loop.BASE + name, "bytes=0-7"), (loop.BASE + name, _span(8, prefix - 8))]
            )
        self.assertEqual([(p, r) for p, r, _ in self.calls if r is not None], ranges)
        self.assertEqual(len(self.calls), 6)
        self.assertEqual(self.calls[1][:2], (loop.BASE + loop.INDEX, None))

    def _encode(self):
        selected = fq.plan(loop.REPO, budget=f"{self.budget} B", endpoint=self.endpoint)
        info = selected.receipt()
        self._check_metadata_only()
        self.assertEqual((selected.repo_id, selected.commit), (loop.REPO, loop.SHA))
        self.assertTrue(selected.feasible)
        self.assertEqual(selected.source_bytes, self.source_size)
        self.assertEqual(selected.minimum_bytes, self.minimum)
        self.assertEqual((selected.step, selected.remaining_bytes), (1, 7))
        self.assertEqual(selected.next_upgrade_bytes, 512)
        self.assertEqual(info["http"]["payload_bytes"], 0)
        self.assertEqual(info["http"]["index_bytes"], len(self.files[loop.INDEX]))
        for name, group, width in [(_K, 0, 520), (_K, 1, 516), (_W, 0, 258), (_W, 1, 258)]:
            self.assertEqual(selected.locate(name, group)["size"], width)
        self.calls.clear()
        bill = fq.compress(
            loop.REPO,
            output=self.archive,
            budget=self.budget,
            revision=selected.commit,
            endpoint=self.endpoint,
            expected_header_sha256=info["header_sha256"],
        )
        self.assertTrue(self.calls[0][0].endswith("/revision/" + loop.SHA))
        self.assertEqual(info["http"]["payload_bytes"], 0)
        self.assertEqual(bill["commit"], selected.commit)
        self.assertEqual(bill["http"]["payload_bytes"], self.source_size)
        self.assertEqual(bill["http"]["payload_requests"], 4)
        # Check actual HTTP ranges independently of the receipt counters. Each
        # shard must have a disjoint contiguous cover from byte 0 to EOF.
        for name in [_ONE, _TWO]:
            spans = sorted(
                tuple(map(int, r.removeprefix("bytes=").split("-")))
                for p, r, _ in self.calls
                if p == loop.BASE + name
            )
            cursor = 0
            for first, last in spans:
                self.assertEqual(first, cursor)
                cursor = last + 1
            self.assertEqual(cursor, len(self.files[name]))
        blob = self.archive.read_bytes()
        self.assertEqual(bill["bytes"], self.budget - 7)
        self.assertEqual(len(blob), bill["bytes"])
        self.assertEqual(bill["sha256"], _digest(blob))
        self.assertEqual(blob, fq.dumps(self.arrays, cap=self.budget))
        return bill

    def _restore(self):
        restored = fq.decompress(self.archive, output=self.dest, max_shard_size=3000)
        self.assertEqual(restored["payload_bytes"], self.source_size)
        self.assertEqual(restored["oversized"], [_W])
        self.assertEqual(restored["shards"], 3)
        self.assertEqual(restored["bytes"], sum(p.stat().st_size for p in self.dest.iterdir()))
        index = json.loads(Path(restored["index"]).read_bytes())
        self.assertEqual(set(index["weight_map"]), set(self.weights))
        self.assertEqual(index["metadata"]["total_size"], self.source_size)
        return index["weight_map"]

    def test_multishard_public_round_trip(self):
        bill = self._encode()
        info = fq.inspect(self.archive, verbose=True)
        self.assertTrue(info["ledger_checked"])
        self.assertFalse(info["verified"])
        self.assertEqual(info["packets"], 8)
        self.assertEqual(
            info["split"], {"header": bill["header_bytes"], "raw": 16, "code": 1536, "scales": 16}
        )
        # Each raw scalar is one field, irrespective of its byte width.
        coded_fields = 4 * 9 + 2 * 17 + 2 * 17
        self.assertEqual(info["fields"], bill["header_bytes"] + coded_fields + 5)
        self.assertEqual(set(info["arrays"]), set(self.weights))
        audit = fq.verify(self.archive, expected_sha256=bill["sha256"])
        self.assertTrue(audit["verified"])
        self.assertEqual(audit["sha256"], bill["sha256"])
        self.assertEqual(audit["split"], bill["split"])
        self._restore()
        for source in [self.dest, self.dest / loop.INDEX]:
            local = fq.plan(source, budget=self.budget)
            self.assertEqual(local.source_bytes, self.source_size)
            self.assertEqual(local.receipt()["header_sha256"], bill["header_sha256"])
            self.assertEqual(local.actual_bytes, bill["bytes"])
            self.assertIsNone(local.commit)
        with fq.open(self.archive) as reader:
            for key in [_A, _B, _Z]:
                np.testing.assert_array_equal(reader.tensor(key, native=True), self.arrays[key])
            self.assertFalse(np.array_equal(reader.tensor(_K, native=True), self.arrays[_K]))

    @unittest.skipUnless(find_spec("safetensors"), "optional external safetensors library")
    def test_external_deserializer_checks_exported_native_bytes(self):
        from safetensors import deserialize

        self._encode()
        refs = self._restore()
        seen = set()
        with fq.open(self.archive) as reader:
            for shard in self.dest.glob("*.safetensors"):
                for key, tensor in deserialize(shard.read_bytes()):
                    self.assertNotIn(key, seen)
                    seen.add(key)
                    self.assertEqual(refs[key], shard.name)
                    self.assertEqual((tensor["dtype"], tuple(tensor["shape"])), self.specs[key])
                    expected = reader.tensor(key, native=True).tobytes()
                    self.assertEqual(bytes(tensor["data"]), expected)
        self.assertEqual(seen, set(self.weights))

    def test_preflight_and_interrupted_write_leave_no_archive(self):
        for options in [
            {"budget": self.minimum - 1},
            {"budget": self.budget, "expected_header_sha256": "0" * 64},
        ]:
            self.calls.clear()
            with self.assertRaises(ValueError):
                fq.compress(loop.REPO, output=self.archive, endpoint=self.endpoint, **options)
            self._check_metadata_only()
            self.assertEqual(list(self.tmp.iterdir()), [])
        payload_requests = []

        def fail_second_payload(path, headers, body):
            name = path.path.removeprefix(loop.BASE)
            start = int(headers["Content-Range"].split("-")[0].split()[1])
            if start >= loop._prefix(self.files[name]):
                payload_requests.append(name)
                if len(payload_requests) == 2:
                    return 200, {}, b""
            return 206, headers, body

        self.fault = fail_second_payload
        with self.assertRaisesRegex(ValueError, "requires 206"):
            fq.compress(loop.REPO, output=self.archive, budget=self.budget, endpoint=self.endpoint)
        self.assertEqual(len(payload_requests), 2)
        self.assertEqual(list(self.tmp.iterdir()), [])
        self.archive.write_bytes(b"keep")
        self.calls.clear()
        with self.assertRaises(FileExistsError):
            fq.compress(loop.REPO, output=self.archive, endpoint=self.endpoint)
        self.assertEqual(self.archive.read_bytes(), b"keep")
        self.assertEqual(self.calls, [])

    def _url(self, blob):
        self.files = {"weights.fq": blob}
        return self.endpoint.removesuffix("/mirror") + loop.BASE + "weights.fq"

    def test_late_export_failure_and_content_digest(self):
        blob = fq.dumps(self.arrays, cap=self.budget)
        with fq.open(blob) as reader:
            second = reader.locate(_W, 0)["offset"]
            raw = reader.locate(_Z, 0)["offset"]
        altered = bytearray(blob)
        altered[raw] ^= 1
        url = self._url(bytes(altered))
        info = fq.inspect(url)
        self.assertEqual(info["http"]["range_bytes"], info["header_bytes"])
        self.assertFalse(info["verified"])
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            fq.verify(url, expected_sha256=_digest(blob))
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            fq.decompress(url, output=self.dest, expected_sha256=_digest(blob))
        self.assertFalse(self.dest.exists())

        def fail_after_first_shard(_, headers, body):
            if headers["Content-Range"].startswith(f"bytes {second}-"):
                return 200, {}, b""
            return 206, headers, body

        self.fault = fail_after_first_shard
        with self.assertRaisesRegex(ValueError, "requires 206"):
            fq.decompress(url, output=self.dest, max_shard_size=3000)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_remote_group_and_expert_touch_only_the_selected_packets(self):
        prefix = "model.layers.2.mlp.experts."
        stacked = prefix + "gate_up_proj.weight"
        split = prefix + "1.down_proj.weight"
        values = np.linspace(-0.91, 0.79, 3 * 1024, dtype="<f4").reshape(3, 32, 32)
        state = {
            stacked: fq.bf16_bits(values),
            split: values[1].astype("<f2"),
            prefix + "0.down_proj.weight": values[0].astype("<f2"),
            "model.layers.3.mlp.experts.1.down_proj.weight": values[2].astype("<f2"),
        }
        blob = fq.dumps(state, roles={stacked: 32, split: 16})
        url = self._url(blob)
        with fq.open(blob) as local, fq.open(url) as remote:
            h = local.layout.header_length
            self.assertEqual(remote.http, {"range_requests": 2, "range_bytes": h})
            # At the anchor, a 1,024-scalar d32 group has four 130-byte packets.
            offset = local.runs[stacked][0].offset + 520
            down = local.runs[split][0].offset
            digest = _digest(blob[offset : offset + 520])
            self.calls.clear()
            group = remote.read_group(stacked, 1, expected_sha256=digest)
            np.testing.assert_array_equal(group, local.tensor(stacked)[1].ravel())
            self.assertEqual([r for _, r, _ in self.calls], [_span(offset, 520)])
            self.calls.clear()
            expert = remote.read_expert(layer=2, expert=1, native=True)
            self.assertEqual(set(expert), {stacked, split})
            np.testing.assert_array_equal(expert[stacked], local.tensor(stacked, native=True)[1])
            np.testing.assert_array_equal(expert[split], local.tensor(split, native=True))
            self.assertCountEqual(
                [r for _, r, _ in self.calls], [_span(offset, 520), _span(down, 1032)]
            )
            with self.assertRaisesRegex(ValueError, "group SHA-256 mismatch"):
                remote.read_group(stacked, 1, expected_sha256="0" * 64)
        checked = fq.verify(url, expected_sha256=_digest(blob))
        self.assertEqual(checked["http"]["range_bytes"], len(blob))
        self.assertTrue(checked["verified"])


if __name__ == "__main__":
    unittest.main()
