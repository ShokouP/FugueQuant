"""Single-threaded loopback HTTP fixtures. Never contact a real model repository."""

import http.client as http
import json
import math
import struct
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np

from fuguequant import hub
from fuguequant.archive import DTYPES
from fuguequant.layout import MAX_HEADER, Layout

SHA = "abcd" * 10
REPO = "Demo/Weights-0.1"
BASE = f"/mirror/{REPO}/resolve/{SHA}/"
MODEL = "model.safetensors"
INDEX = MODEL + ".index.json"


def _json(obj):
    return json.dumps(obj, separators=(",", ":")).encode()


def _safe(rows):
    header = {}
    payload = bytearray()
    for key, label, values in rows:
        array = np.asarray(values, dtype=DTYPES[label])
        start = len(payload)
        payload.extend(array.tobytes())
        header[key] = {"dtype": label, "shape": array.shape, "data_offsets": [start, len(payload)]}
    raw = _json(header)
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw + payload


def _prefix(blob):
    return 8 + int.from_bytes(blob[:8], "little")


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        status, headers, data = self.server.reply(self.path, self.headers)
        self.send_response(status)
        for key, value in headers.items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class HubTests(unittest.TestCase):
    def setUp(self):
        # Serve the pending request synchronously just before reading its response.
        # No background threads or separate processes. Bodies fit socket buffers.
        server = HTTPServer(("127.0.0.1", 0), _Handler)
        self.addCleanup(server.server_close)
        server.timeout = 1
        server.reply = self.reply
        self.endpoint = f"http://127.0.0.1:{server.server_port}/mirror"
        self.files = {MODEL: _safe([("a", "BF16", [[0x3F80, 0xBF80], [0, 5]])])}
        self.calls = []
        self.raw_info = None
        self.fault = None
        original_connect = http.HTTPConnection.connect
        original_get = http.HTTPConnection.getresponse

        def connect(conn):
            self.assertEqual((conn.host, conn.port), server.server_address)
            original_connect(conn)

        def respond(conn):
            server.handle_request()
            return original_get(conn)

        for cls, method, impl in [
            (http.HTTPConnection, "connect", connect),
            (http.HTTPSConnection, "connect", lambda _: self.fail("external HTTP access")),
            (http.HTTPConnection, "getresponse", respond),
        ]:
            p = patch.object(cls, method, impl)
            p.start()
            self.addCleanup(p.stop)

    def info(self):
        return _json({"sha": SHA, "siblings": [{"rfilename": f} for f in self.files]})

    def reply(self, path, headers):
        requested = headers.get("Range")
        self.calls.append((path, requested, dict(headers.items())))
        parsed = urlsplit(path)
        if parsed.path.startswith(f"/mirror/api/models/{REPO}/revision/"):
            data = self.info() if self.raw_info is None else self.raw_info
            return 200, {"Content-Length": len(data)}, data
        if not parsed.path.startswith(BASE):
            return 404, {}, b""
        name = parsed.path[len(BASE) :]
        if name not in self.files:
            return 404, {}, b""
        blob = self.files[name]
        if requested is None:
            return 200, {"Content-Length": len(blob)}, blob
        a, b = map(int, requested.removeprefix("bytes=").split("-"))
        body = blob[a : b + 1]
        fields = {
            "Content-Length": len(body),
            "Content-Range": f"bytes {a}-{b}/{len(blob)}",
            "X-Repo-Commit": SHA,
            "ETag": '"v1"',
        }
        if self.fault:
            return self.fault(parsed, fields, body)
        return 206, fields, body

    def source(self, **options):
        return hub.HubSource(REPO, endpoint=self.endpoint, **options)

    def test_single_pinned_plan_and_bits(self):
        head = _prefix(self.files[MODEL])
        with self.source(revision="refs/pr/7") as src:
            self.assertEqual(src.commit, SHA)
            self.assertEqual(src.specs, {"a": ("BF16", (2, 2))})
            self.assertEqual(Layout.from_specs(src.specs).receipt()["positions"], 4)
            self.assertEqual(
                [(path, span) for path, span, _ in self.calls],
                [
                    (f"/mirror/api/models/{REPO}/revision/refs%2Fpr%2F7", None),
                    (BASE + MODEL, "bytes=0-7"),
                    (BASE + MODEL, f"bytes=8-{head - 1}"),
                ],
            )
            self.assertEqual(
                src.stats,
                {
                    "api_bytes": len(self.info()),
                    "index_bytes": 0,
                    "header_bytes": head,
                    "header_requests": 2,
                    "payload_bytes": 0,
                    "payload_requests": 0,
                },
            )
            src.stats["header_bytes"] = -1
            self.assertEqual(src.stats["header_bytes"], head)
            self.assertEqual(src.read("a", 4, 0).size, 0)
            for start, count in [(-1, 0), (3, 2), (0, -1), (True, 1), (0, 0.5)]:
                with self.assertRaises(ValueError):
                    src.read("a", start, count)
            self.assertEqual(len(self.calls), 3)
            first = src.read("a", 0, 2)
            self.assertTrue(first.flags.c_contiguous)
            self.assertEqual(first.dtype, np.dtype("<u2"))
            np.testing.assert_array_equal(first, [0x3F80, 0xBF80])
            first[0] = 0
            self.assertEqual(src.read("a", 0, 1).item(), 0x3F80)
            np.testing.assert_array_equal(src.read("a", 2, 2), [0, 5])
            self.assertEqual(src.stats["payload_bytes"], 8)
            self.assertEqual(src.stats["payload_requests"], 1)
        src.close()
        with self.assertRaises(ValueError):
            src.read("a", 0, 1)
        for _, _, headers in self.calls:
            self.assertEqual(headers["Accept-Encoding"], "identity")
            self.assertFalse(
                {"authorization", "cookie", "proxy-authorization"} & {k.lower() for k in headers}
            )

    def test_sharded_subfolder_out_of_order_exact_io(self):
        # Physical order c, a, b in the first shard differs from FQ order a, b, c.
        one = _safe([("c", "F32", -3.5), ("a", "I16", [-1]), ("b", "F16", [2, 3])])
        two = _safe([("d", "U8", [1, 2, 3, 4])])
        refs = {key: "A.safetensors" for key in "abc"}
        refs["d"] = "B.safetensors"
        index = _json({"weight_map": refs})
        self.files.update(
            {
                "alt/A.safetensors": one,
                "alt/B.safetensors": two,
                "alt/" + INDEX: index,
                "alt/unused.safetensors": b"not a shard",
                "alt/config.json": b"{}",
            }
        )
        with self.source(revision=SHA, subfolder="alt") as src:
            self.assertEqual(src.stats["header_bytes"], _prefix(one) + _prefix(two))
            self.assertEqual(src.stats["header_requests"], 4)
            self.assertEqual(src.stats["index_bytes"], len(index))
            self.assertEqual(src.stats["payload_bytes"], 0)
            self.assertEqual(src.specs["c"], ("F32", ()))
            for key, values in zip(sorted(src.specs), [[-1], [2, 3], [-3.5], [1, 2, 3, 4]]):
                out = src.read(key, 0, math.prod(src.specs[key][1]))
                np.testing.assert_array_equal(out, values)
            self.assertEqual(src.stats["payload_bytes"], 14)
            self.assertEqual(src.stats["payload_requests"], 3)
        self.assertTrue(all(path.startswith(BASE + "alt/") for path, _, _ in self.calls[1:]))
        skips = ("unused", "config.json")
        self.assertFalse(any(word in path for path, _, _ in self.calls for word in skips))

    def test_mixed_order_in_memory_archive_matches_local_arrays(self):
        from fuguequant.archive import dumps
        from fuguequant.core import write_archive
        from fuguequant.sdk import plan

        arrays = {
            "z.bias": np.array([3.25], "<f4"),
            "a.scale": np.array([11, 22, 33], "<i2"),
            "m.weight": np.arange(1024, dtype="<f2").reshape(2, 512) / np.float16(512),
        }
        labels = ["F32", "I16", "F16"]
        rows = [(k, label, array) for label, (k, array) in zip(labels, arrays.items())]
        self.files = {MODEL: _safe(rows)}
        roles = {"z.bias": 0, "a.scale": 0, "m.weight": 64}
        with self.source() as src, BytesIO() as out:
            selected = plan(src, roles=roles)
            self.assertEqual(selected.receipt()["http"]["payload_bytes"], 0)
            write_archive(src, selected, out)
            self.assertEqual(src.stats["payload_bytes"], sum(x.nbytes for x in arrays.values()))
            self.assertEqual(src.stats["payload_requests"], 2)
            self.assertEqual(out.getvalue(), dumps(arrays, roles=roles))

    def test_chunk_boundaries_and_random_slices(self):
        blob = _safe([("a", "I32", list(range(10))), ("b", "U8", [1])])
        self.files = {MODEL: blob}
        with patch.object(hub, "_BLOCK", 13), self.source() as src:
            np.testing.assert_array_equal(src.read("a", 0, 3), [0, 1, 2])
            np.testing.assert_array_equal(src.read("a", 3, 7), list(range(3, 10)))
            self.assertEqual(src.stats["payload_bytes"], 40)
            self.assertEqual(src.stats["payload_requests"], 4)
            self.assertEqual(src.read("b", 0, 1).item(), 1)
            self.assertEqual(src.stats["payload_bytes"], 41)
            np.testing.assert_array_equal(src.read("a", 4, 2), [4, 5])
            self.assertEqual(src.stats["payload_bytes"], 54)

    def test_file_resolution_and_bounded_seeking(self):
        self.files = {"dir/x.fq": b"0123456789"}
        commit, url = hub.resolve_file(REPO, "dir/x.fq", endpoint=self.endpoint)
        expected = self.endpoint.removesuffix("/mirror") + BASE + "dir/x.fq"
        self.assertEqual((commit, url), (SHA, expected))
        with hub.HTTPRangeReader(url, commit=commit) as reader:
            self.assertEqual(reader.size, 10)
            self.assertEqual(reader.read_at(0, 1), b"0")
            self.assertEqual(reader.stats, {"range_bytes": 1, "range_requests": 1})
            self.assertEqual(reader.read_at(2, 4), b"2345")
            self.assertEqual(reader.tell(), 0)
            self.assertEqual(reader.seek(-3, 2), 7)
            self.assertEqual(reader.read(7), b"789")
            self.assertEqual(reader.read(9), b"")
            self.assertEqual(reader.seek(-5, 1), 5)
            self.assertEqual(reader.read(2), b"56")
            self.assertEqual(reader.stats, {"range_bytes": 10, "range_requests": 4})
            for action in [
                reader.read,
                lambda: reader.seek(-1),
                lambda: reader.seek(11),
                lambda: reader.read_at(9, 2),
                lambda: reader.read(MAX_HEADER + 1),
            ]:
                with self.assertRaises(ValueError):
                    action()
        with self.assertRaises(ValueError):
            reader.read_at(0, 1)
        with self.assertRaises(ValueError):
            hub.resolve_file(REPO, "missing.fq", endpoint=self.endpoint)

    def test_fq_probe_is_reused(self):
        self.files = {"demo.fq": b"0123456789abcdefBODY"}
        _, url = hub.resolve_file(REPO, "demo.fq", endpoint=self.endpoint)
        with hub.HTTPRangeReader(url, probe_size=16) as reader:
            self.assertEqual(reader.read(16), b"0123456789abcdef")
            self.assertEqual(reader.stats, {"range_bytes": 16, "range_requests": 1})
            self.assertEqual(reader.read(4), b"BODY")
            self.assertEqual(reader.stats, {"range_bytes": 20, "range_requests": 2})

    def test_remote_archive_open_and_one_group(self):
        from fuguequant.archive import dumps
        from fuguequant.io import open as open_fq

        values = np.arange(2000, dtype="<i2")
        blob = dumps({"raw": values}, roles={"raw": 0})
        self.files = {"nested/demo.fq": blob}
        with open_fq(f"hf://{REPO}/nested/demo.fq", endpoint=self.endpoint) as remote:
            self.assertEqual(remote.commit, SHA)
            header = len(blob) - values.nbytes
            self.assertEqual(remote.http, {"range_bytes": header, "range_requests": 2})
            np.testing.assert_array_equal(remote.read_group("raw", 1), values[1024:])
            self.assertEqual(
                remote.http, {"range_bytes": header + values[1024:].nbytes, "range_requests": 3}
            )

    def test_redirect_and_stale_range_retry(self):
        def stale(path, fields, body):
            if not path.query:
                fields["Content-Range"] = "bytes 0-0/500"
            return 206, fields, body

        self.fault = stale
        with self.source() as src:
            self.assertEqual(src.stats["header_requests"], 2)
            self.assertEqual(len(self.calls), 5)
            self.assertEqual(self.calls[2][0], BASE + MODEL + "?fq_range=0-7")

        def redirect(path, fields, body):
            if not path.query:
                return 302, {"Location": path.path + "?signed=example"}, b""
            return 206, fields, body

        self.calls.clear()
        self.fault = redirect
        with self.source() as src:
            self.assertEqual(src.read("a", 0, 1).item(), 0x3F80)
            self.assertEqual(len(self.calls), 7)
            self.assertEqual(self.calls[-2][1], self.calls[-1][1])

    def test_ignored_range_never_reads_a_full_body(self):
        self.fault = lambda *_: (200, {"Content-Length": 2**38}, b"")
        url = self.endpoint.removesuffix("/mirror") + BASE + MODEL
        with (
            patch.object(http.HTTPResponse, "read", side_effect=AssertionError("body read")),
            self.assertRaisesRegex(ValueError, "requires 206"),
        ):
            hub.HTTPRangeReader(url)
        self.assertEqual(len(self.calls), 1)

    def test_bad_range_framing_and_retry_limits(self):
        bad = [
            (206, {"Content-Range": "bytes 0-7/*"}, 1),
            (206, {"Content-Range": "bytes 0-7/7"}, 1),
            (206, {"Content-Range": "bytes 8-15/100"}, 2),
            (206, {"Content-Length": "900000000"}, 1),
            (206, {"Content-Length": "6"}, 1),
            (206, {"Content-Encoding": "gzip"}, 1),
            (206, {"Transfer-Encoding": "chunked"}, 1),
            (206, {"X-Repo-Commit": "f" * 40}, 1),
            (302, {"Location": "http://127.0.0.1:1/escape"}, 1),
            (302, {"Location": BASE + MODEL}, 6),
            (403, {}, 2),
            (404, {}, 1),
            (416, {}, 1),
        ]
        for status, update, expected_requests in bad:
            with self.subTest(status=status, update=update):
                self.calls.clear()
                self.fault = lambda _, h, b, status=status, update=update: (status, h | update, b)
                with self.assertRaises(ValueError):
                    self.source()
                self.assertEqual(len(self.calls), 1 + expected_requests)
        self.fault = lambda _, h, b: (206, h, b[:-1])
        with self.assertRaisesRegex(ValueError, "short HTTP response"):
            self.source()

    def test_object_changed_between_plan_and_first_payload(self):
        for field in ["ETag", "Content-Range"]:
            self.fault = None
            with self.source() as src:

                def change(_, headers, body, field=field):
                    if field == "ETag":
                        headers[field] = '"v2"'
                    else:
                        headers[field] = headers[field].split("/")[0] + "/10000"
                    return 206, headers, body

                self.fault = change
                with self.assertRaisesRegex(ValueError, "changed"):
                    src.read("a", 0, 1)
                self.assertEqual(src.stats["payload_bytes"], 0)

    def test_invalid_hub_parameters_before_io(self):
        for kwargs in [
            {"repo_id": "../bad"},
            {"repo_id": "two/slash/id"},
            {"revision": ".."},
            {"subfolder": "/bad"},
            {"subfolder": "x/../../y"},
            {"timeout": 0},
            {"timeout": math.inf},
            {"endpoint": "http://example.invalid"},
            {"endpoint": "https://name@example.invalid"},
            {"endpoint": "file:///tmp"},
            {"endpoint": self.endpoint + "?extra=1"},
        ]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                hub.HubSource(**({"repo_id": REPO, "endpoint": self.endpoint} | kwargs))
        with self.assertRaises(ValueError):
            hub.resolve_file(REPO, "../x.fq", endpoint=self.endpoint)
        self.assertEqual(self.calls, [])

    def test_bad_snapshot_and_pin(self):
        for info in [
            b'{"sha":"x","sha":"y"}',
            b"not JSON",
            b"[]",
            _json({"sha": "main", "siblings": [{"rfilename": MODEL}]}),
            _json({"sha": SHA, "siblings": [{"rfilename": MODEL}] * 2}),
            _json({"sha": SHA, "siblings": []}),
        ]:
            self.raw_info = info
            with self.assertRaises(ValueError):
                self.source()
        self.raw_info = self.info()
        with self.assertRaisesRegex(ValueError, "requested commit"):
            self.source(revision="f" * 40)
        with patch.object(hub, "_API_LIMIT", 8), self.assertRaisesRegex(ValueError, "oversized"):
            self.source()
        self.assertTrue(all(span is None for _, span, _ in self.calls))

    def test_bad_inventory_index_and_prefix(self):
        good = self.files[MODEL]
        correct = _json({"weight_map": {"a": MODEL}})
        for files in [
            {MODEL: good, "second.safetensors": good},
            {MODEL: good, INDEX: correct, "two.safetensors.index.json": correct},
            {MODEL: good, INDEX: _json({"weight_map": {"a": "../bad.safetensors"}})},
            {INDEX: correct},
            {MODEL: good, INDEX: _json({"weight_map": {"absent": MODEL}})},
            {MODEL: good, INDEX: _json({"weight_map": {"a": MODEL, "b": MODEL}})},
            {MODEL: struct.pack("<Q", MAX_HEADER + 1) + good[8:]},
            {MODEL: struct.pack("<Q", 0) + good[8:]},
            {MODEL: good[:-1]},
        ]:
            self.files = files
            with self.assertRaises(ValueError):
                self.source()
        self.assertTrue(all("../" not in path for path, _, _ in self.calls))


if __name__ == "__main__":
    unittest.main()
