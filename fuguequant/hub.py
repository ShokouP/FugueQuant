"""Anonymous, commit-pinned Hub sources and bounded HTTP byte ranges."""

from __future__ import annotations

import http.client as http
import json
import math
import re
from threading import RLock
from urllib.parse import quote, urljoin, urlsplit

import numpy as np

from .archive import DTYPES
from .layout import MAX_HEADER, MAX_LEAVES, need

_HUB = "https://huggingface.co"
_BLOCK = 8 << 20
_API_LIMIT = 8 << 20
_MAX_SHARDS = 1024
_MAX_SIZE = (1 << 63) - 1
_LOOPBACK = {"127.0.0.1", "::1"}
_COMMIT = re.compile(r"[a-fA-F0-9]{40}")
_RANGE = re.compile(r"bytes ([0-9]{1,19})-([0-9]{1,19})/([0-9]{1,19})", re.IGNORECASE)


def _url(url):
    need(
        isinstance(url, str)
        and 0 < len(url) <= 16384
        and url.isascii()
        and url.isprintable()
        and not any(c in url for c in " \\#"),
        "invalid HTTP URL",
    )
    u = urlsplit(url)
    need(u.hostname and u.username is None and u.port != 0, "invalid HTTP authority")
    need(
        u.scheme == "https" or (u.scheme == "http" and u.hostname in _LOOPBACK),
        "HTTPS required outside numeric loopback",
    )
    return u


def _check_timeout(timeout):
    need(type(timeout) in (int, float) and 0 < timeout <= 3600, "invalid network timeout")


class _StaleRange(ValueError):
    """An intermediary may have cached another range under this URL."""


def _get_once(url, timeout, limit, *, span=None, size=None, etag=None, commit=None):
    # Direct connections only. No user credentials, environment proxies or automatic
    # redirect/error body reads. Keep the original Range through signed redirects.
    origin = _url(url)
    headers = {"Accept-Encoding": "identity", "Connection": "close", "User-Agent": "FugueQuant"}
    if span is not None:
        start, end = span
        headers["Range"] = f"bytes={start}-{end}"
    for _ in range(6):
        u = _url(url)
        if origin.hostname in _LOOPBACK:
            need(u.netloc == origin.netloc and u.scheme == origin.scheme, "off-loopback redirect")
        else:
            need(u.scheme == "https" and u.hostname not in _LOOPBACK, "unsafe HTTP redirect")
        scheme = http.HTTPSConnection if u.scheme == "https" else http.HTTPConnection
        conn = scheme(u.hostname, u.port, timeout=timeout)
        try:
            target = (u.path or "/") + ("?" + u.query if u.query else "")
            conn.request("GET", target, headers=headers)
            with conn.getresponse() as response:
                status = response.status
                linked = response.getheader("X-Repo-Commit")
                if commit is not None and linked is not None:
                    need(commit == linked.lower(), "inconsistent Hub commit")
                if status in (301, 302, 303, 307, 308):
                    location = response.getheader("Location")
                    need(location and len(location) <= 16384, "missing or long HTTP redirect")
                    url = urljoin(url, location)
                    continue
                if status in (403, 408, 500, 502, 503, 504):
                    raise _StaleRange(f"HTTP {status} fetching public data")
                if span is not None:
                    need(status == 206, f"HTTP Range requires 206, received {status}")
                    match = _RANGE.fullmatch(response.getheader("Content-Range", ""))
                    need(match is not None, "invalid Content-Range")
                    first, last, total = map(int, match.groups())
                    if (first, last) != span:
                        raise _StaleRange("incorrect Content-Range")
                    need(last < total <= _MAX_SIZE, "invalid HTTP object size")
                    need(size is None or total == size, "HTTP object size changed")
                    tag = response.getheader("ETag")
                    need(etag is None or tag == etag, "HTTP object ETag changed")
                else:
                    need(status == 200, f"HTTP {status} fetching public metadata")
                    total, tag = None, None
                need(
                    response.getheader("Content-Encoding", "identity").lower() == "identity",
                    "unexpected HTTP content coding",
                )
                length = response.getheader("Content-Length")
                transfer = response.getheader("Transfer-Encoding")
                need(
                    transfer is None or (transfer.lower() == "chunked" and length is None),
                    "unexpected HTTP framing",
                )
                if length is not None:
                    need(
                        re.fullmatch("[0-9]{1,19}", length) and int(length) <= limit,
                        "invalid or oversized HTTP body",
                    )
                    if span is not None:
                        need(int(length) == limit, "incorrect HTTP range length")
                data = response.read(limit + 1)
                need(len(data) <= limit, "oversized HTTP response")
                if span is not None or length is not None:
                    expected = limit if span is not None else int(length)
                    need(len(data) == expected, "short HTTP response")
                return data, total, tag
        finally:
            conn.close()
    raise ValueError("too many HTTP redirects")


def _get(url, timeout, limit, **kwargs):
    for attempt in range(2):
        try:
            return _get_once(url, timeout, limit, **kwargs)
        except (_StaleRange, OSError, http.HTTPException) as exc:
            if attempt:
                if isinstance(exc, _StaleRange):
                    raise
                # Never include a signed redirect URL or an arbitrary error body.
                raise OSError(f"public HTTP read failed ({type(exc).__name__})") from None
            span = kwargs.get("span")
            if span is not None and not urlsplit(url).query:
                url += f"?fq_range={span[0]}-{span[1]}"


class HTTPRangeReader:
    """Seekable read-only HTTP object with strict ranges and no disk cache.

    Opening fetches one byte by default. read_at() requires an exact in-bounds
    slice. read() advances the cursor, permitting short reads only at EOF.
    Both require an explicit byte count at most MAX_HEADER (64 MiB).
    """

    def __init__(self, url, *, timeout=30, probe_size=1, commit=None):
        _check_timeout(timeout)
        need(type(probe_size) is int and 0 < probe_size <= 16, "invalid probe size")
        self._lock = RLock()
        self._url, self._timeout, self._commit = url, timeout, commit
        self.closed, self._pos = False, 0
        self.prefix, self.size, self._etag = _get(
            url, timeout, probe_size, span=(0, probe_size - 1), commit=commit
        )
        self._bytes, self._requests = probe_size, 1

    @property
    def stats(self):
        """Snapshot of body bytes and successful ranged GETs, including the probe."""
        with self._lock:
            return {"range_bytes": self._bytes, "range_requests": self._requests}

    def read_at(self, offset, count):
        with self._lock:
            need(not self.closed, "closed HTTP reader")
            need(type(offset) is int and 0 <= offset <= self.size, "invalid byte offset")
            need(
                type(count) is int and 0 <= count <= min(self.size - offset, MAX_HEADER),
                "invalid byte count",
            )
            end = offset + count
            if end <= len(self.prefix):
                return self.prefix[offset:end]
            parts = []
            while offset < end:
                n = min(end - offset, _BLOCK)
                piece, _, self._etag = _get(
                    self._url,
                    self._timeout,
                    n,
                    span=(offset, offset + n - 1),
                    size=self.size,
                    etag=self._etag,
                    commit=self._commit,
                )
                self._bytes += n
                self._requests += 1
                parts.append(piece)
                offset += n
            return b"".join(parts)

    def tell(self):
        with self._lock:
            need(not self.closed, "closed HTTP reader")
            return self._pos

    def seek(self, offset, whence=0):
        with self._lock:
            need(not self.closed, "closed HTTP reader")
            need(type(whence) is int and whence in (0, 1, 2), "invalid seek mode")
            need(type(offset) is int, "invalid byte offset")
            dest = (0, self._pos, self.size)[whence] + offset
            need(0 <= dest <= self.size, "seek outside HTTP object")
            self._pos = dest
            return dest

    def read(self, size=-1):
        with self._lock:
            need(type(size) is int and 0 <= size <= MAX_HEADER, "explicit bounded size required")
            result = self.read_at(self._pos, min(size, self.size - self._pos))
            self._pos += len(result)
            return result

    def close(self):
        with self._lock:
            self.closed = True

    def __enter__(self):
        need(not self.closed, "closed HTTP reader")
        return self

    def __exit__(self, *exc):
        self.close()


def _path(text):
    need(
        isinstance(text, str)
        and 0 < len(text) <= 1024
        and text.isprintable()
        and not any(c in text for c in "\\:#?%")
        and all(part not in ("", ".", "..") for part in text.split("/")),
        "invalid relative Hub path",
    )
    return quote(text, safe="/")


def _unique(pairs):
    data = dict(pairs)
    need(len(data) == len(pairs), "duplicate Hub metadata key")
    return data


def _snapshot(repo_id, revision, endpoint, timeout):
    _check_timeout(timeout)
    need(
        isinstance(repo_id, str)
        and repo_id.count("/") <= 1
        and all(
            re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}", part)
            and not part.endswith((".", "-"))
            and ".." not in part
            and "--" not in part
            for part in repo_id.split("/")
        ),
        "invalid public Hub model ID",
    )
    _path(revision)
    need(not _url(endpoint).query and "?" not in endpoint, "invalid Hub endpoint")
    root = endpoint.rstrip("/")
    api = f"{root}/api/models/{repo_id}/revision/{quote(revision, safe='')}"
    data, _, _ = _get(api, timeout, _API_LIMIT)
    try:
        info = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("excessive Hub metadata nesting") from exc
    need(isinstance(info, dict), "invalid Hub metadata")
    sha = info.get("sha")
    need(isinstance(sha, str) and _COMMIT.fullmatch(sha), "missing Hub commit SHA")
    sha = sha.lower()
    if _COMMIT.fullmatch(revision):
        need(sha == revision.lower(), "Hub did not resolve the requested commit")
    siblings = info.get("siblings")
    need(isinstance(siblings, list) and siblings, "missing Hub file listing")
    files = set()
    for item in siblings:
        name = item.get("rfilename") if isinstance(item, dict) else None
        need(isinstance(name, str) and name and name not in files, "invalid Hub file listing")
        files.add(name)
    return sha, f"{root}/{repo_id}/resolve/{sha}/", files, len(data)


def resolve_file(repo_id, filename, *, revision="main", endpoint=_HUB, timeout=30):
    """Return (commit, immutable resolve URL) for a listed public model file."""
    path = _path(filename)
    commit, base, names, _ = _snapshot(repo_id, revision, endpoint, timeout)
    need(filename in names, "requested file absent from Hub snapshot")
    return commit, base + path


class HubSource:
    """Read public safetensors at one Hub commit, with one shared payload buffer.

    The constructor only retrieves repository metadata, an optional JSON index
    and the shard headers. read(key, start, count) works in scalar elements.
    """

    def __init__(self, repo_id, *, revision="main", subfolder="", endpoint=_HUB, timeout=30):
        from .safetensors import parse_header, parse_index

        prefix = ""
        if subfolder != "":
            _path(subfolder)
            prefix = subfolder + "/"
        self.repo_id = repo_id
        self.commit, base, names, api_bytes = _snapshot(repo_id, revision, endpoint, timeout)
        self._stats = {
            "api_bytes": api_bytes,
            "index_bytes": 0,
            "header_bytes": 0,
            "payload_bytes": 0,
            "header_requests": 0,
            "payload_requests": 0,
        }
        members = {
            name[len(prefix) :]
            for name in names
            if name.startswith(prefix) and "/" not in name[len(prefix) :]
        }
        indexes = [name for name in members if name.endswith(".safetensors.index.json")]
        shards = {}
        if indexes:
            need(len(indexes) == 1, "multiple safetensors indexes in Hub folder")
            index, _, _ = _get(
                base + _path(prefix + indexes[0]), timeout, MAX_HEADER, commit=self.commit
            )
            self._stats["index_bytes"] = len(index)
            for key, name in parse_index(index).items():
                need(name in members, "Hub shard missing from snapshot")
                shards.setdefault(name, set()).add(key)
            del index
        else:
            files = [name for name in members if name.endswith(".safetensors")]
            need(len(files) == 1, "expected one safetensors file or one shard index")
            shards[files[0]] = None
        need(0 < len(shards) <= _MAX_SHARDS, "invalid Hub shard count")
        self.specs, self._entries, self._readers = {}, {}, []
        self._lock = RLock()
        self._cache = (None, 0, b"")
        self.closed = False
        remaining = MAX_HEADER
        try:
            for name, expected in sorted(shards.items()):
                reader = HTTPRangeReader(
                    base + _path(prefix + name), timeout=timeout, probe_size=8, commit=self.commit
                )
                self._readers.append(reader)
                n = int.from_bytes(reader.prefix, "little")
                need(0 < n <= min(remaining, reader.size - 8), "invalid Hub header size")
                remaining -= n
                header = parse_header(reader.prefix + reader.read_at(8, n), reader.size)
                self._stats["header_bytes"] += reader.stats["range_bytes"]
                self._stats["header_requests"] += reader.stats["range_requests"]
                if expected is not None:
                    need(header.keys() == expected, "Hub index and shard keys differ")
                need(len(self.specs) + len(header) <= MAX_LEAVES, "too many Hub tensors")
                for key, (dtype, shape, offset, nbytes) in header.items():
                    need(key not in self.specs, "duplicate tensor across Hub shards")
                    self.specs[key] = (dtype, shape)
                    self._entries[key] = (reader, offset, dtype, shape, nbytes)
            # FQ visits keys in lexical order, which need not be the shard's
            # physical order. Only merge consecutive short tensors in both.
            adjacent, stop = None, 0
            for key in sorted(self._entries, reverse=True):
                reader, offset, dtype, shape, nbytes = self._entries[key]
                end = offset + nbytes
                if nbytes >= _BLOCK or adjacent != (reader, end):
                    stop = end
                adjacent = (reader, offset) if nbytes < _BLOCK else None
                self._entries[key] = (reader, offset, dtype, shape, stop)
        except BaseException:
            self.close()
            raise

    @property
    def stats(self):
        """Successful HTTP response body accounting. Cache hits do not add bytes."""
        with self._lock:
            return self._stats.copy()

    def read(self, key, start, count):
        """Return a new flat little-endian array. BF16 is represented as uint16 bits."""
        with self._lock:
            need(not self.closed, "closed Hub source")
            reader, offset, dtype, shape, stop = self._entries[key]
            total = math.prod(shape)
            need(type(start) is int and 0 <= start <= total, "invalid element start")
            need(type(count) is int and 0 <= count <= total - start, "invalid element count")
            out = np.empty(count, dtype=DTYPES[dtype])
            dest = memoryview(out).cast("B")
            pos = offset + start * out.itemsize
            while dest:
                source, at, block = self._cache
                if source is not reader or not at <= pos < at + len(block):
                    at = pos
                    block = reader.read_at(pos, min(_BLOCK, stop - pos))
                    self._stats["payload_bytes"] += len(block)
                    self._stats["payload_requests"] += 1
                    self._cache = (reader, at, block)
                local = pos - at
                take = min(len(dest), len(block) - local)
                dest[:take] = memoryview(block)[local : local + take]
                dest = dest[take:]
                pos += take
            return out

    def close(self):
        with self._lock:
            self.closed = True
            self._cache = (None, 0, b"")
            for reader in self._readers:
                reader.close()

    def __enter__(self):
        need(not self.closed, "closed Hub source")
        return self

    def __exit__(self, *exc):
        self.close()
