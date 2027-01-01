"""Local and remote random access to the same FQ packets."""

from __future__ import annotations

import math
import re
from functools import cached_property
from hashlib import sha256
from threading import RLock

import numpy as np

from . import _codec
from .archive import DTYPES, Reader, _finite, bf16_bits, bf16_float
from .hub import _HUB, HTTPRangeReader, resolve_file
from .layout import need
from .planner import Plan


def _digest(value):
    need(
        isinstance(value, str) and re.fullmatch(r"[a-fA-F0-9]{64}", value),
        "expected 64 hexadecimal digits for SHA-256",
    )
    return value.lower()


class ArchiveReader(Reader):
    """Inspect a directory once. Fetch only the requested packet ranges thereafter."""

    def __init__(
        self,
        source,
        *,
        revision="main",
        endpoint=_HUB,
        timeout=30,
        expected_sha256=None,
        backend=None,
        s3_client=None,
        s3_version_id=None,
        s3_region="us-east-1",
    ):
        self.commit = None
        s3 = isinstance(source, str) and source.startswith("s3://")
        need(
            s3 or (s3_client is None and s3_version_id is None and s3_region == "us-east-1"),
            "S3 options require an s3:// archive",
        )
        if expected_sha256 is not None:
            expected_sha256 = _digest(expected_sha256)
        if isinstance(source, str) and source.startswith("hf://"):
            parts = source[5:].split("/", 2)
            need(len(parts) == 3, "expected hf://owner/repository/file.fq")
            self.commit, source = resolve_file(
                "/".join(parts[:2]), parts[2], revision=revision, endpoint=endpoint, timeout=timeout
            )
        else:
            need(revision == "main" and endpoint == _HUB, "revision and endpoint need hf://")
        if s3 or (isinstance(source, str) and source.startswith(("https://", "http://"))):
            self._backend = backend or _codec
            self._lock = RLock()
            if s3:
                from .s3 import S3RangeReader

                self._file = S3RangeReader(
                    source,
                    client=s3_client,
                    version_id=s3_version_id,
                    region=s3_region,
                    timeout=timeout,
                )
            else:
                self._file = HTTPRangeReader(
                    source, timeout=timeout, probe_size=16, commit=self.commit
                )
            try:
                self._parse()
                if expected_sha256 is not None:
                    need(self.sha256() == expected_sha256, "SHA-256 mismatch")
            except BaseException:
                self.close()
                raise
        else:
            need(
                not isinstance(source, str) or "://" not in source,
                "use a local archive, HTTPS, s3://bucket/key or hf://owner/repo/file.fq",
            )
            super().__init__(source, expected_sha256=expected_sha256, backend=backend)

    @property
    def http(self):
        """Successful object range body bytes and request count, excluding Hub discovery."""
        return getattr(self._file, "stats", None)

    @property
    def s3_version_id(self):
        """The S3 object version, when pinned or returned by the supplied client."""
        return getattr(self._file, "version_id", None)

    @cached_property
    def plan(self):
        return Plan(self.layout, step=self.step)

    def locate(self, name, group=0):
        return self.plan.locate(name, group)

    def upgrade_threshold(self, name, group=0):
        return self.plan.upgrade_threshold(name, group)

    def group_bytes(self, name, group=0, *, expected_sha256=None):
        """Read the exact group extent, including final packet padding."""
        pos = self.locate(name, group)
        data = self._read(pos["offset"], pos["size"])
        if expected_sha256 is not None:
            need(sha256(data).hexdigest() == _digest(expected_sha256), "group SHA-256 mismatch")
        return data

    def read_group(self, name, group=0, *, native=False, expected_sha256=None):
        """Decode up to 1,024 positions. The optional digest covers just this group."""
        span = self.locate(name, group)
        payload = self.group_bytes(name, group, expected_sha256=expected_sha256)
        dtype, d = span["dtype"], span["d"]
        if d:
            values = self._backend.decode(payload, d, self._books)[: span["n"]]
            need(len(values) == span["n"], "short group decode")
            if native:
                with np.errstate(over="raise", invalid="raise"):
                    return bf16_bits(values) if dtype == "BF16" else values.astype(DTYPES[dtype])
            return values
        values = np.frombuffer(payload, DTYPES[dtype])
        _finite(values, dtype)
        return bf16_float(values) if dtype == "BF16" and not native else values.copy()

    def expert_tensor(self, name, expert, *, native=False):
        """Slice a known stacked tensor [expert, ...] along axis zero."""
        shape = self.layout.by[name][1]
        need(
            len(shape) >= 2 and type(expert) is int and 0 <= expert < shape[0],
            "invalid stacked expert selection",
        )
        count = math.prod(shape[1:])
        return self.read(name, expert * count, count, native=native).reshape(shape[1:])

    def read_expert(self, layer, expert, *, native=False):
        """Return named weights for one expert in a conventional layer.

        Recognizes layers.N...experts.E.<projection> and three-dimensional
        layers.N...experts.<projection> stacks. Never infers a gate or a router.
        For other naming schemes use expert_tensor with an explicit name.
        """
        need(
            type(layer) is int and layer >= 0 and type(expert) is int and expert >= 0,
            "expected nonnegative layer and expert indices",
        )
        out = {}
        for name, (_, shape, _) in self.layout.by.items():
            parts = name.split(".")
            if "experts" not in parts:
                continue
            i = parts.index("experts")
            if not any(parts[j : j + 2] == ["layers", str(layer)] for j in range(i - 1)):
                continue
            if i + 1 < len(parts) and parts[i + 1].isdecimal():
                if parts[i + 1] == str(expert):
                    out[name] = self.tensor(name, native=native)
            elif len(shape) == 3:
                out[name] = self.expert_tensor(name, expert, native=native)
        if not out:
            raise KeyError(f"no expert {expert} in layer {layer} under the supported names")
        return out


def open(source, **kwargs):
    """Open local .fq, bytes, an HTTPS URL, s3://bucket/key or hf://owner/repo/name.fq.

    An optional expected_sha256 hashes the ENTIRE archive before returning.
    Use read_group(..., expected_sha256=...) for a trusted partial check.
    """
    return ArchiveReader(source, **kwargs)
