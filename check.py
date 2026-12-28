"""Independent small arithmetic and wire checks for demo.py."""
import io
from contextlib import redirect_stdout
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from struct import pack

import demo as d


def solve(a, rhs):
    # Ordinary tridiagonal elimination over rationals, without modular arithmetic.
    b, z = [F(a)] * len(rhs), list(rhs)
    for i in range(1, len(rhs)):
        b[i] += 1 / b[i-1]
        z[i] += z[i-1] / b[i-1]
    x = [0] * (len(rhs)+1)
    for i in reversed(range(len(rhs))):
        x[i] = (z[i] - x[i+1]) / b[i]
    return tuple((v + F(1, 2)) % 1 - F(1, 2) for v in x[:-1])


def oracle(x, size, a):
    # Independent exponent, rounding, solve and gain search for the four rows.
    unit = 1
    while unit <= max(map(abs, x)):
        unit *= 2
    choices = [(0,) * 6]
    for scale in (unit, 2*unit, 4*unit):
        y = []
        for j in range(0, 6, size):
            w = (0,) + x[j:j+size] + (0,)
            n = [round(F(a*w[i] - w[i-1] + w[i+1], scale)) for i in range(1, size+1)]
            y.extend(scale*t for t in solve(a, n))
        choices.append(tuple(y))
    return min(choices, key=lambda y: sum((s-t)**2 for s, t in zip(x, y)))


def check():
    # Cross-check the separate full-format table by arithmetic only.
    full = ((32, 4, 7, 10), (20, 16, 6, 4), (8, 32, 6, 5))
    assert all(size*ids*groups == 1280 for size, ids, width, groups in full)
    assert [(g*(w*i+2), g*(i+1)) for _, i, w, g in full] == [(300, 50), (392, 68), (970, 165)]
    head, exps, pool, loss = d.prepare(d.SOURCE)
    assert d.COST == ((3, 2), (4, 3), (8, 4))
    assert exps == [1, 2, 2, 0]
    for m, (size, a, q, w) in enumerate(((6, 2, 169, 1), (3, 5, 135, 1), (2, 16, 257, 2))):
        points = []
        for k in range(q):
            buf = k.to_bytes(w, "little") + bytes(w*(6//size-1)) + pack("<e", 1)
            y = d.restore(buf, m, 0)[:size]
            z = (0,) + y + (0,)
            assert (q * y[0]) % q == k and d.index(y, m) == k
            assert all((a*z[i] + z[i+1] - z[i-1]) % 1 == 0 for i in range(1, size+1))
            points.append(y)
        assert len(set(points)) == q
        for i, row in enumerate(d.SOURCE):
            assert d.restore(pool[i][m], m, exps[i]) == oracle(row, size, a)
    # Counterexample for a single fixed gain at the cell boundary in mode H.
    corner = (F(-1, 2),) * 2
    assert d.index(corner, 2) == 137 and d.sse(corner, points[137]) == F(485, 514)
    assert min((d.sse(corner, y), k) for k, y in enumerate(points)) == (F(1, 514), 136)

    records = []
    for p in product(range(3), repeat=4):
        blob = d.emit(head, exps, pool, p)
        rows, fields = d.read(blob)
        assert len(blob) == 32 + p.count(1) + 5*p.count(2)
        assert fields == 28 + p.count(1) + 2*p.count(2)
        assert all(y == d.restore(pool[i][p[i]], p[i], exps[i]) for i, y in enumerate(rows))
        s = 0
        for i, (x, y) in enumerate(zip(d.SOURCE, rows)):
            num = sum((u-v)**2 for u, v in zip(x, y))
            den = sum(u*u for u in x)
            assert num <= den
            t = round(16777216*num/den) if den else 0
            assert t == loss[i][p[i]]
            s += t
        records.append((s, len(blob), fields, p))
    for b, f in product(range(31, 53), range(27, 37)):
        best = min((r for r in records if r[1] <= b and r[2] <= f), default=None)
        assert d.choose(loss, b, f) == best
    assert d.choose(loss, *d.CAPS) == (2059862, 38, 31, (2, 0, 1, 0))
    for caps in ((37, 31), (38, 30)):
        assert d.choose(loss, *caps) == (3262193, 34, 30, (1, 0, 1, 0))
    assert d.choose(loss, 31, 36) is None and d.choose(loss, 52, 27) is None
    assert d.choose([(1, 0, 2)]*2, 21, 19)[-1] == (0, 1)
    assert d.choose([(0, 0, 0)], 99, 99)[-1] == (0,)
    assert pool[0][2].hex() == "800000000000003c" and pool[2][0] == bytes(3)

    # Partial final tile, row boundary inside a tile and negative input.
    raw = ((3, 1, -1, 4), (0, -3, 0, 1))
    meta, e, packets, ls = d.prepare(raw)
    for p in product(range(3), repeat=2):
        y, _ = d.read(d.emit(meta, e, packets, p))
        assert tuple(map(len, y)) == (4, 4)
        short = y[1][2:]
        assert ls[1][p[1]] == round(16777216*(short[0]**2 + (1-short[1])**2))

    blob = d.emit(head, exps, pool, (2, 0, 1, 0))
    corrupt = [blob[:5], blob[:-1], blob+b"x", b"?" + blob[1:],
               blob[:8]+b"\x03"+blob[9:], blob[:12]+b"\xff\xff"+blob[14:],
               blob[:20]+b"\xa9"+blob[21:], blob[:-2]+b"\x00\x7c"]
    for bad in corrupt:
        try:
            d.read(bad)
        except ValueError:
            continue
        raise AssertionError("malformed stream accepted")
    out = io.StringIO()
    with redirect_stdout(out):
        d.report()
    assert out.getvalue() == Path(__file__).with_name("expected.txt").read_text(encoding="utf-8")
    print("PASS  561 codewords, 12 candidates, 81 layouts, 220 budget pairs")
    print("PASS  zero, ties, insufficient budgets, wrapping, padding, 8 malformed streams, snapshot")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so assertions remain enabled")
    check()
