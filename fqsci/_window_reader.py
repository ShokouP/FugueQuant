"""Small private directory view for canonical science anchors only.

For the exact two-row layout the anchor is a raw descriptor followed by a
uniform residual, including the final packet. No file-dependent state is
carried between opens. The regular reader handles every other directory.
"""

from __future__ import annotations

import json
import re
import struct
from types import SimpleNamespace

from fuguequant.archive import Reader
from fuguequant.layout import Run, need, price, settings

from ._frame import MAX_ARCHIVE, MAX_COUNT, MAX_SIDE
from .codec import DATA, META

_TAIL = (
    b',"format":1,"settings":'
    + json.dumps(
        settings("standard"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    + b"}"
)
_ROWS = re.compile(
    rb'\{"arrays":\[\["science\.descriptor","U8",\[([1-9][0-9]{0,7})\],0,0,\1\],'
    rb'\["science\.residual","F32",\[([1-9][0-9]{0,6})\],(16|32|64),\1,([1-9][0-9]{0,7})\]\]'
)


class WindowReader(Reader):
    """Private to windows.open_field. Only used for descriptor and packet access."""

    def _parse(self):
        self.short_header = False
        size = self._file.seek(0, 2)
        need(size <= MAX_ARCHIVE, "oversized science archive")
        top = self._read(0, 16)
        magic, n = struct.unpack("<8sQ", top)
        if magic != b"EPATM01\n" or not len(_TAIL) < n <= 4096:
            return super()._parse()
        body = self._read(16, n)
        if not body.endswith(_TAIL):
            return super()._parse()
        rows = _ROWS.fullmatch(body, 0, n - len(_TAIL))
        if rows is None:
            return super()._parse()
        descriptor, count, d, cost = map(int, rows.groups())
        expected, fields = price(d, count)
        need(
            descriptor <= MAX_SIDE + (1 << 20) and count <= 2 * MAX_COUNT,
            "oversized science stream",
        )
        need(cost == expected and size == 16 + n + descriptor + cost, "packet length mismatch")
        self.size = size
        self.layout = SimpleNamespace(
            profile="standard", by={META: ("U8", (descriptor,), 0), DATA: ("F32", (count,), d)}
        )
        self.runs = {
            META: [Run(0, 0, descriptor, 16 + n, descriptor, descriptor)],
            DATA: [Run(d, 0, count, 16 + n + descriptor, cost, fields)],
        }
        # Keep the official equality/validation contract and avoid shared mutable settings.
        self._books = settings("standard")
        self.short_header = True
