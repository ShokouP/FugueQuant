"""Offline range and integration checks. Never construct a cloud client."""

import json
import re
import unittest
from contextlib import redirect_stdout
from hashlib import sha256
from io import BytesIO, StringIO
from unittest.mock import patch

import numpy as np

import fuguequant as fq
from fuguequant.s3 import S3RangeReader

URI = "s3://example-bucket/folder/a%20b%2B%E6%96%87.fq"
TAG = '"opaque-12"'


class _Stream(BytesIO):
    def __init__(self, data):
        super().__init__(data)
        self.reads = 0

    def read(self, n=-1):
        if n < 0:
            raise AssertionError("unbounded read")
        self.reads += 1
        return super().read(min(n, 19))


class _Client:
    def __init__(self, data, version="v1"):
        self.data = data
        self.version = version
        self.calls = []
        self.streams = []
        self.update = {}
        self.extra = 0

    def get_object(self, **params):
        self.calls.append(params)
        first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", params["Range"]).groups())
        body = _Stream(self.data[first : last + 1 + self.extra])
        self.streams.append(body)
        result = {
            "ResponseMetadata": {"HTTPStatusCode": 206},
            "ContentLength": last - first + 1,
            "ContentRange": f"bytes {first}-{last}/{len(self.data)}",
            "ETag": TAG,
            "Body": body,
        }
        if self.version is not None:
            result["VersionId"] = self.version
        return result | self.update


class S3Tests(unittest.TestCase):
    def setUp(self):
        # The unsigned path is tested via a stub of the shared HTTPS transport.
        deny = patch("http.client.HTTPSConnection.connect", side_effect=AssertionError("network"))
        deny.start()
        self.addCleanup(deny.stop)
        self.data = bytes(range(128))
        self.client = _Client(self.data)

    def test_bounded_random_access_and_cursor(self):
        with S3RangeReader(URI, client=self.client) as r:
            self.assertEqual((r.size, r.version_id, r.etag), (128, "v1", TAG))
            self.assertEqual(r.read(16), self.data[:16])
            self.assertEqual(
                self.client.calls,
                [
                    {
                        "Bucket": "example-bucket",
                        "Key": "folder/a b+文.fq",
                        "Range": "bytes=0-15",
                    }
                ],
            )
            self.assertEqual(r.read_at(17, 101), self.data[17:118])
            self.assertEqual(r.tell(), 16)
            self.assertEqual(r.seek(-4, 2), 124)
            self.assertEqual(r.read(100), self.data[-4:])
            self.assertEqual(r.read(1), b"")
            self.assertEqual(r.stats, {"range_bytes": 121, "range_requests": 3})
            for call in self.client.calls[1:]:
                self.assertEqual((call["IfMatch"], call["VersionId"]), (TAG, "v1"))
            for bad in [
                r.read,
                lambda: r.read_at(-1, 2),
                lambda: r.read_at(128, 2),
                lambda: r.read_at(True, 1),
                lambda: r.seek(129),
            ]:
                with self.assertRaises(ValueError):
                    bad()
        self.assertTrue(all(stream.closed for stream in self.client.streams))
        with self.assertRaises(ValueError):
            r.read_at(0, 1)

    def test_unversioned_and_small_transport_chunks(self):
        self.client.version = None
        with patch("fuguequant.s3._BLOCK", 7), S3RangeReader(URI, client=self.client) as r:
            self.assertEqual(r.read_at(27, 17), self.data[27:44])
        self.assertEqual(
            [call["Range"] for call in self.client.calls[1:]],
            ["bytes=27-33", "bytes=34-40", "bytes=41-43"],
        )
        self.assertTrue(all("VersionId" not in call for call in self.client.calls))
        self.assertEqual(self.client.calls[-1]["IfMatch"], TAG)

    def test_errors_close_without_consuming_the_body(self):
        for update in [
            {"ResponseMetadata": {"HTTPStatusCode": 200}},
            {"ResponseMetadata": {}},
            {"ContentRange": "bytes 0-15/*"},
            {"ContentRange": "bytes 1-16/128"},
            {"ContentRange": "bytes 0-15/15"},
            {"ContentLength": 127},
            {"ContentEncoding": "gzip"},
            {"ETag": None},
            {"ETag": 'W/"weak"'},
            {"VersionId": "v2"},
        ]:
            self.client.update = update
            with self.subTest(update=update), self.assertRaises(ValueError):
                S3RangeReader(URI, client=self.client, version_id="v1")
            body = self.client.streams[-1]
            self.assertTrue(body.closed)
            self.assertEqual(body.reads, 0)

    def test_inconsistent_later_response_and_short_or_long_body(self):
        with S3RangeReader(URI, client=self.client, version_id="v1") as r:
            self.assertEqual(self.client.calls[0]["VersionId"], "v1")
            for update in [
                {"ETag": '"other"'},
                {"VersionId": "v2"},
                {"VersionId": None},
                {"ContentRange": "bytes 16-31/200"},
            ]:
                self.client.update = update
                with self.subTest(update=update), self.assertRaises(ValueError):
                    r.read_at(16, 16)
                self.assertTrue(self.client.streams[-1].closed)
            self.client.update = {}
            for delta in [-1, 1]:
                self.client.extra = delta
                with self.assertRaises(ValueError):
                    r.read_at(16, 16)
                self.assertTrue(self.client.streams[-1].closed)
            self.assertEqual(r.stats, {"range_bytes": 16, "range_requests": 1})

    def test_bad_uri_and_no_fallback_on_client_failure(self):
        for uri in [
            "http://host/key",
            "s3://bad",
            "s3://user:pw@bucket/x",
            "s3://example//key",
            "s3://example/a/%2e%2e/x",
            "s3://example/a%0Dx",
            "s3://example/k?param=x",
            "s3://example/x#y",
            "s3://example/%zz",
            "s3://example/%FF",
            "s3://192.0.2.1/x",
        ]:
            with self.subTest(uri=uri), self.assertRaises(ValueError):
                S3RangeReader(uri, client=self.client)
        for kw in [{"region": "bad/region"}, {"version_id": ""}, {"probe_size": 17}]:
            with self.assertRaises(ValueError):
                S3RangeReader(URI, client=self.client, **kw)
        self.assertEqual(self.client.calls, [])
        with (
            patch.object(self.client, "get_object", side_effect=OSError("private detail")),
            self.assertRaises(OSError) as raised,
        ):
            S3RangeReader(URI, client=self.client)
        self.assertNotIn("private detail", str(raised.exception))

    def test_unsigned_url_mapping_and_mandatory_tag(self):
        def get(url, timeout, n, *, span, **_):
            self.assertEqual(
                url,
                ("https://s3.eu-west-1.amazonaws.com/test.bucket/path/a%3Fb.fq?versionId=id%2B1"),
            )
            self.assertEqual(timeout, 5)
            return self.data[span[0] : span[0] + n], len(self.data), TAG

        with (
            patch("fuguequant.hub._get", side_effect=get),
            S3RangeReader(
                "s3://test.bucket/path/a%3Fb.fq", region="eu-west-1", version_id="id+1", timeout=5
            ) as r,
        ):
            self.assertEqual(r.read_at(97, 20), self.data[97:117])
        with (
            patch("fuguequant.hub._get", return_value=(self.data[:16], 128, None)),
            self.assertRaises(ValueError),
        ):
            S3RangeReader(URI)

    def test_public_api_header_group_and_digest(self):
        key = "model.layers.3.mlp.experts.up_proj.weight"
        values = np.linspace(-1.3, 0.8, 2048, dtype="<f4").reshape(2, 32, 32)
        blob = fq.dumps({key: values}, roles={key: 32})
        client = _Client(blob)
        projected = fq.plan(URI, s3_client=client, s3_version_id="v1", s3_region="eu-west-1")
        self.assertEqual(projected.stored_bytes, len(blob))
        self.assertFalse(projected.hypothetical)
        self.assertEqual(projected.http["range_bytes"], projected.layout.header_length)
        self.assertEqual(len(client.calls), 2)
        client.calls.clear()
        with (
            fq.open(blob) as local,
            fq.open(URI, s3_client=client, s3_version_id="v1") as remote,
        ):
            h = local.layout.header_length
            self.assertEqual(remote.s3_version_id, "v1")
            self.assertEqual(remote.http, {"range_bytes": h, "range_requests": 2})
            self.assertEqual(
                [c["Range"] for c in client.calls], ["bytes=0-15", f"bytes=16-{h - 1}"]
            )
            digest = sha256(blob[h + 520 :]).hexdigest()
            expected = local.tensor(key)[1]
            result = remote.read_group(key, 1, expected_sha256=digest)
            np.testing.assert_array_equal(result, expected.ravel())
            self.assertEqual(client.calls[-1]["Range"], f"bytes={h + 520}-{h + 1039}")
            self.assertEqual(remote.http, {"range_bytes": h + 520, "range_requests": 3})
            np.testing.assert_array_equal(remote.read_expert(3, 1)[key], expected)
        self.assertTrue(all(stream.closed for stream in client.streams))
        self.assertEqual(fq.inspect(URI, s3_client=client)["http"]["range_bytes"], h)
        checked = fq.verify(URI, s3_client=client, expected_sha256=sha256(blob).hexdigest())
        self.assertTrue(checked["verified"])
        self.assertEqual(checked["http"]["range_bytes"], len(blob))

    def test_unsigned_cli_plan_and_inspect(self):
        from fuguequant.__main__ import main

        blob = fq.dumps({"small": np.array([-4, 0, 2], "<i2")})

        def get(url, timeout, n, *, span, **_):
            self.assertEqual(
                url, "https://example-bucket.s3.eu-west-2.amazonaws.com/model.fq?versionId=7"
            )
            return blob[span[0] : span[0] + n], len(blob), TAG

        for action in ["plan", "inspect"]:
            out = StringIO()
            args = [
                action,
                "s3://example-bucket/model.fq",
                "--s3-region",
                "eu-west-2",
                "--s3-version-id",
                "7",
            ]
            with patch("fuguequant.hub._get", side_effect=get), redirect_stdout(out):
                self.assertEqual(main(args), 0)
            report = json.loads(out.getvalue())
            self.assertEqual(report["bytes"], len(blob))
            self.assertEqual(report["http"]["range_bytes"], len(blob) - 6)


if __name__ == "__main__":
    unittest.main()
