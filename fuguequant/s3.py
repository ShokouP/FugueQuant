"""Read bounded S3 object ranges without creating a credential-bearing client."""

from __future__ import annotations

import re
from collections.abc import Mapping
from contextlib import closing
from threading import RLock
from urllib.parse import quote, unquote

from .hub import _BLOCK, _MAX_SIZE, _RANGE, HTTPRangeReader, _check_timeout
from .layout import MAX_HEADER, need


def _split(uri):
    need(
        isinstance(uri, str) and uri.startswith("s3://") and len(uri) <= 4096,
        "expected s3://bucket/key",
    )
    bucket, _, raw = uri[5:].partition("/")
    need(
        re.fullmatch(r"[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]", bucket)
        and all(
            not label.startswith("-") and not label.endswith("-") for label in bucket.split(".")
        )
        and ".." not in bucket
        and not re.fullmatch(r"[0-9]+(?:\.[0-9]+){3}", bucket),
        "invalid S3 bucket",
    )
    need(
        not any(c in raw for c in "?#") and not re.search("%(?![a-fA-F0-9]{2})", raw),
        "encode special characters in the S3 key, pass a version separately",
    )
    key = unquote(raw, errors="strict")
    need(
        0 < len(key.encode()) <= 1024
        and key.isprintable()
        and "\\" not in key
        and all(part not in ("", ".", "..") for part in key.split("/")),
        "invalid S3 key",
    )
    return bucket, key


def _version(value):
    need(
        value is None
        or (isinstance(value, str) and 0 < len(value.encode()) <= 1024 and value.isprintable()),
        "invalid S3 version",
    )
    return value


def _tag(value):
    # A strong entity tag is an opaque validator. Do not interpret it as an MD5.
    need(
        isinstance(value, str) and re.fullmatch(r'"[!#-~]{1,256}"', value),
        "expected a quoted strong S3 ETag",
    )
    return value


def _read_body(body, size):
    data = bytearray()
    while len(data) <= size:
        try:
            piece = body.read(size + 1 - len(data))
        except Exception as exc:  # noqa: BLE001 - sanitize arbitrary client error text
            raise OSError(f"S3 body read failed ({type(exc).__name__})") from None
        need(isinstance(piece, bytes) and len(piece) <= size - len(data), "invalid S3 body")
        if not piece:
            break
        data.extend(piece)
    need(len(data) == size, "short S3 body")
    return bytes(data)


class S3RangeReader(HTTPRangeReader):
    """Seekable s3://bucket/key object with a 16-byte FQ probe by default.

    Pass an already configured get_object client for authorized access. The
    caller owns that client and its timeout/retry policy. With no client, use
    unsigned HTTPS in the selected AWS region. No credential discovery occurs.
    """

    def __init__(
        self, uri, *, client=None, version_id=None, region="us-east-1", timeout=30, probe_size=16
    ):
        bucket, key = _split(uri)
        _check_timeout(timeout)
        need(type(probe_size) is int and 1 <= probe_size <= 16, "invalid probe size")
        need(
            isinstance(region, str)
            and re.fullmatch(r"[a-z]{2}(?:-[a-z]+){1,3}-[0-9]+", region)
            and len(region) <= 40,
            "invalid S3 region",
        )
        self._version_id = _version(version_id)
        self._client = client
        if client is None:
            suffix = "amazonaws.com.cn" if region.startswith("cn-") else "amazonaws.com"
            domain = f"s3.{region}.{suffix}"
            # Dots in a bucket name do not match the wildcard TLS certificate.
            base = f"https://{domain}/{bucket}" if "." in bucket else f"https://{bucket}.{domain}"
            url = f"{base}/{quote(key, safe='/')}"
            if version_id is not None:
                url += "?versionId=" + quote(version_id, safe="")
            super().__init__(url, timeout=timeout, probe_size=probe_size)
            _tag(self._etag)
            return

        need(callable(getattr(client, "get_object", None)), "expected an S3 get_object client")
        self._bucket, self._key = bucket, key
        self._lock = RLock()
        self.closed, self._pos = False, 0
        self._bytes, self._requests = 0, 0
        self._etag, self.size = None, None
        self.prefix = self._fetch(0, probe_size)

    @property
    def version_id(self):
        """Explicit version or the first version observed from an injected client."""
        return self._version_id

    @property
    def etag(self):
        return self._etag

    def _fetch(self, first, count):
        last = first + count - 1
        params = {"Bucket": self._bucket, "Key": self._key, "Range": f"bytes={first}-{last}"}
        if self._version_id is not None:
            params["VersionId"] = self._version_id
        if self._etag is not None:
            params["IfMatch"] = self._etag
        try:
            result = self._client.get_object(**params)
        except Exception as exc:  # noqa: BLE001 - the injected client defines its own errors
            # Client error strings can contain signed URLs. Never retry anonymously.
            raise OSError(f"S3 GetObject failed ({type(exc).__name__})") from None
        need(isinstance(result, Mapping), "invalid S3 response")
        body = result.get("Body")
        need(callable(getattr(body, "close", None)), "missing S3 body stream")
        with closing(body):
            meta = result.get("ResponseMetadata")
            need(
                isinstance(meta, Mapping) and meta.get("HTTPStatusCode") == 206,
                "S3 range requires HTTP 206",
            )
            encoding = result.get("ContentEncoding", "identity")
            need(isinstance(encoding, str) and encoding.lower() == "identity", "encoded S3 body")
            length = result.get("ContentLength")
            need(
                (type(length) is int and length == count) or length == str(count),
                "incorrect S3 ContentLength",
            )
            span = result.get("ContentRange")
            parsed = _RANGE.fullmatch(span) if isinstance(span, str) else None
            need(parsed is not None, "invalid S3 ContentRange")
            start, end, total = map(int, parsed.groups())
            need((start, end) == (first, last) and last < total <= _MAX_SIZE, "wrong S3 range")
            need(self.size is None or total == self.size, "S3 object size changed")
            etag = _tag(result.get("ETag"))
            need(self._etag is None or self._etag == etag, "S3 ETag changed")
            version = _version(result.get("VersionId"))
            if self._etag is not None or self._version_id is not None:
                need(version == self._version_id, "S3 VersionId changed")
            data = _read_body(body, count)
        self.size, self._etag, self._version_id = total, etag, version
        self._bytes += count
        self._requests += 1
        return data

    def read_at(self, offset, count):
        if self._client is None:
            return super().read_at(offset, count)
        with self._lock:
            need(not self.closed, "closed S3 reader")
            need(type(offset) is int and 0 <= offset <= self.size, "invalid byte offset")
            need(
                type(count) is int and 0 <= count <= min(MAX_HEADER, self.size - offset),
                "invalid byte count",
            )
            end = offset + count
            if end <= len(self.prefix):
                return self.prefix[offset:end]
            chunks = []
            while offset < end:
                n = min(_BLOCK, end - offset)
                chunks.append(self._fetch(offset, n))
                offset += n
            return b"".join(chunks)
