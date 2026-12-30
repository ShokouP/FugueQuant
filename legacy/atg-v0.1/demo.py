"""Tiny exact-arithmetic demonstration. The CY06 stream is local to this example."""
from fractions import Fraction as F
from struct import Struct, pack, unpack

STEP = 1 << 24
HEADER = Struct("<4sHH")
SOURCE = ((1, 0, 0, 0, 0, 0), (3, 1, 1, 0, 0, 0),
          (0, 2, 0, 1, 0, -2), (0, 0, 0, 0, 0, 0))
CAPS = (38, 31)


def design(d, a):
    c = [1, 0]
    for _ in range(d):
        c.insert(0, a * c[0] + c[1])
    q, g = c[0], c[1:-1]
    r = tuple((-1)**i * x for i, x in enumerate(g))
    u = tuple(x * pow(g[0], -1, q) % q for x in g)
    width = ((q - 1).bit_length() + 7) // 8
    return d, a, q, r, u, width


MODES = (design(6, 2), design(3, 5), design(2, 16))
COST = tuple((6 // d * w + 2, 6 // d + 1) for d, _, _, _, _, w in MODES)


def index(x, mode):
    d, a, q, r, _, _ = MODES[mode]
    v = (0,) + x + (0,)
    n = (round(a * v[i] + v[i+1] - v[i-1]) for i in range(1, d+1))
    return sum(s * z for s, z in zip(r, n)) % q


def packet(tile, mode, exp, gain):
    d, _, _, _, _, width = MODES[mode]
    if gain == 0:
        return bytes(COST[mode][0])
    x = tuple(F(t, gain << exp) for t in tile) + (0,) * (6 - len(tile))
    ids = (index(x[i:i+d], mode) for i in range(0, 6, d))
    return b"".join(k.to_bytes(width, "little") for k in ids) + pack("<e", gain)


def restore(buf, mode, exp):
    _, _, q, _, u, width = MODES[mode]
    gain, = unpack("<e", buf[-2:])
    if gain not in (0, 1, 2, 4) or buf[-1] & 128 or not 0 <= exp <= 15:
        raise ValueError("unsupported scale")
    out = []
    for p in range(0, len(buf) - 2, width):
        k = int.from_bytes(buf[p:p+width], "little")
        if k >= q:
            raise ValueError("invalid index")
        for j in u:
            t = k * j % q
            out.append(F((t - q if 2*t >= q else t) * (int(gain) << exp), q))
    return tuple(out)


def sse(x, y):
    return sum((a-b)**2 for a, b in zip(x, y))


def grid(x, y):
    energy = sum(t*t for t in x)
    return round(STEP * sse(x, y) / energy) if energy else 0


def tiles(x):
    return [x[i:i+6] for i in range(0, len(x), 6)]


def prepare(rows):
    if not rows or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("expected a nonempty rectangle")
    src = tuple(v for row in rows for v in row)
    if any(type(v) is not int or abs(v) >= 32768 for v in src):
        raise ValueError("expected integers in [-32767,32767]")
    head = HEADER.pack(b"CY06", len(rows), len(rows[0]))
    scales, packets, losses = [], [], []
    for x in tiles(src):
        exp = max(map(abs, x)).bit_length()
        scales.append(exp)
        pool, score = [], []
        for m in range(3):
            options = [packet(x, m, exp, g) for g in (0, 1, 2, 4)]
            best = min(options, key=lambda b: sse(x, restore(b, m, exp)))
            pool.append(best)
            score.append(grid(x, restore(best, m, exp)))
        packets.append(pool)
        losses.append(tuple(score))
    return head, scales, packets, losses


def choose(losses, byte_cap, field_cap):
    # Each exact charge pair keeps the lowest loss and lexicographically first prefix.
    fixed = HEADER.size + 3 * len(losses)
    states = {(fixed, fixed): (0, ())}
    for row in losses:
        nxt = {}
        for (b, f), (cost, prefix) in states.items():
            for m, (db, df) in enumerate(COST):
                key = b + db, f + df
                if key[0] <= byte_cap and key[1] <= field_cap:
                    item = cost + row[m], prefix + (m,)
                    if key not in nxt or item < nxt[key]:
                        nxt[key] = item
        states = nxt
    return min(((s, b, f, path) for (b, f), (s, path) in states.items()
                if b <= byte_cap and f <= field_cap), default=None)


def emit(head, scales, packets, modes):
    data = b"".join(packets[i][m] for m in range(3)
                    for i, flag in enumerate(modes) if flag == m)
    return head + bytes(modes) + b"".join(pack("<h", e) for e in scales) + data


def read(blob):
    if len(blob) < HEADER.size:
        raise ValueError("short header")
    magic, nr, nc = HEADER.unpack_from(blob)
    n = (nr * nc + 5) // 6
    start, pos = HEADER.size, HEADER.size + 3*n
    flags = blob[start:start+n]
    if magic != b"CY06" or n == 0 or len(blob) < pos or max(flags) > 2:
        raise ValueError("invalid metadata")
    if pos + sum(COST[m][0] for m in flags) != len(blob):
        raise ValueError("invalid length")
    result, fields = [()] * n, pos
    for m in range(3):
        for i, mode in enumerate(flags):
            if mode == m:
                e, = unpack("<h", blob[start+n+2*i:start+n+2*i+2])
                end = pos + COST[m][0]
                result[i] = restore(blob[pos:end], m, e)
                fields += 1 + (end - pos - 2) // MODES[m][-1]
                pos = end
    flat = tuple(v for tile in result for v in tile)[:nr*nc]
    return tuple(flat[i:i+nc] for i in range(0, len(flat), nc)), fields


def report():
    head, scales, pool, losses = prepare(SOURCE)
    for m, (d, a, q, _, _, w) in enumerate(MODES):
        print("LMH"[m], "d,a,q,width", (d, a, q, w), "packet bytes,fields", COST[m])
    for x, exp, scores in zip(SOURCE, scales, losses):
        print("input", x, "exponent", exp, "losses", scores)
    loss, b, f, path = choose(losses, *CAPS)
    blob = emit(head, scales, pool, path)
    rows, count = read(blob)
    if (len(blob), count) != (b, f):
        raise ValueError("wire accounting mismatch")
    print("caps", CAPS, "choices", "".join("LMH"[m] for m in path))
    print("loss", loss, "bytes", len(blob), "fields", count)
    print("hex", blob.hex())
    for row in rows:
        print("decoded", *row)


if __name__ == "__main__":
    report()
