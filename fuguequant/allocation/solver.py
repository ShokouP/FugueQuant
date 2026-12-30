"""Three-choice solver for shared integer prices and additive integer utilities."""

from dataclasses import dataclass
from heapq import heapify, heappop, heappush, nlargest
from itertools import permutations
from math import gcd, lcm

W = (0, 131, 387)


class Infeasible(ValueError):
    pass


@dataclass(frozen=True)
class Result:
    levels: tuple
    value: int
    cost: int  # normalized units, excludes base
    edits: int
    anchor: tuple
    anchor_cost: int
    price_num: int
    price_den: int
    crossing: tuple | None
    repair: tuple | None  # (permutation, n, p, r) or None
    classes: int  # feasible count states checked with optimized r


def hull(v, w):
    """Nonincreasing edge prices, breaking ties by stream id then by source."""
    _, a, b = w
    scale = lcm(a, b - a, b)
    edges = []
    for i, (x, y, z) in enumerate(v):
        if (y - x) * b >= (z - x) * a:
            edges.append(((x - y) * (scale // a), i, 0, 1))
            edges.append(((y - z) * (scale // (b - a)), i, 1, 2))
        else:
            edges.append(((x - z) * (scale // b), i, 0, 2))
    edges.sort()
    return edges, scale


def anchor(v, w, lower, upper, cap):
    edges, scale = hull(v, w)
    target2 = lower + upper
    z = [0] * len(v)
    cost = 0
    for neg_slope, i, u, t in edges:
        if cap and neg_slope >= 0:
            break
        end = cost + w[t] - w[u]
        if cap and end > upper:
            return tuple(z), cost, -neg_slope, scale, (i, u, t), False
        if not cap and 2 * end >= target2:
            if 2 * cost < target2 and (cost + end) < target2:
                z[i], cost = t, end
            return tuple(z), cost, -neg_slope, scale, (i, u, t), False
        z[i], cost = t, end
    # No crossing before the first nonpositive price, or the empty instance.
    return tuple(z), cost, 0, 1, None, True


def first_choices(v, z, k):
    keep = {}
    for u, t in permutations(range(3), 2):
        # Largest gains, then smallest physical group id.
        keep[u, t] = [
            (g, -i)
            for g, i in nlargest(
                k, ((v[i][t] - v[i][u], -i) for i, origin in enumerate(z) if origin == u)
            )
        ]
    return keep


def best_top(q, state, required):
    while q and state[q[0][1]] != required:
        heappop(q)
    if q:
        g, i = q[0]
        return -g, i
    return None


def two_outlets(v, u, t, w, ordered, n):
    """Generate optimal gains for counts (stay=|pool|-n, to t=p, to w=n-p).
    Live dict shared across yields. Save only the winning counts and reconstruct once.
    """
    state, q1, q2, q3 = {}, [], [], []
    gain = 0
    for rank, i in enumerate(ordered):
        row = v[i]
        if rank < n:
            state[i] = w
            gain += row[w] - row[u]
            q1.append((row[w] - row[t], i))  # w to t
            q2.append((row[w] - row[u], i))  # w to u
        else:
            state[i] = u
            q3.append((row[u] - row[t], i))  # u to t
    heapify(q1)
    heapify(q2)
    heapify(q3)
    yield 0, gain, state
    for p in range(1, n + 1):
        straight = best_top(q1, state, w)
        back = best_top(q2, state, w)
        again = best_top(q3, state, u)
        if again is None or straight[0] >= back[0] + again[0]:
            gain += straight[0]
            state[straight[1]] = t
        else:
            gain += back[0] + again[0]
            i = back[1]
            state[i] = u
            state[again[1]] = t
            heappush(q3, (v[i][u] - v[i][t], i))
        yield p, gain, state


def split_order(v, keep, u, t, w):
    # Always allow a member of the union to go to EITHER outlet.
    pool = {i for _, i in keep[u, t]}
    pool.update(i for _, i in keep[u, w])
    return sorted(pool, key=lambda i: (v[i][u] - v[i][w], i))


def solve(utilities, upper, lower=None, prices=W):
    """Normalized resource. lower=None is cap-only. Other windows have width < b.
    Prices are common to all rows. The cost field uses the input price units.
    """
    if type(upper) is not int or (lower is not None and type(lower) is not int):
        raise ValueError("integer bounds required")
    w = tuple(prices)
    if len(w) != 3 or not all(type(x) is int for x in w) or not (0 == w[0] < w[1] < w[2]):
        raise ValueError("need prices 0<a<b")
    _, a, b = w
    v = tuple(tuple(row) for row in utilities)
    if any(len(row) != 3 or any(type(x) is not int for x in row) for row in v):
        raise ValueError("three integer utilities per group required")
    cap = lower is None
    lo, hi = max(0, 0 if cap else lower), min(upper, b * len(v))
    if lo > hi:
        raise Infeasible("outside physical range")
    if not cap and hi - lo >= b:
        raise ValueError("window must be shorter than largest normalized price")
    z, c, num, den, edge, done = anchor(v, w, lo, hi, cap)
    z_value = sum(row[x] for row, x in zip(v, z))
    div = gcd(num, den)
    num, den = num // div, den // div
    if done:
        if not lo <= c <= hi:
            raise Infeasible("no attainable price")
        return Result(z, z_value, c, 0, z, c, num, den, edge, None, 1)
    # Every optimal repair of minimum edit distance at minimum cost has |change| < b.
    lo, hi = max(lo, c - b + 1), min(hi, c + b - 1)
    k = min(len(v), b + max(a, b - a) - 1)
    keep = first_choices(v, z, k)
    winner = None
    tested = 0
    for order in permutations(range(3)):
        u, t, end = order
        pool = split_order(v, keep, u, t, end)
        side = keep[t, end]
        prefix = [0]
        step = w[end] - w[t]
        peak = 0
        for g, i in side:
            prefix.append(prefix[-1] + g)
            if g > 0 or (g == 0 and step < 0):
                peak += 1
        for n in range(min(k, len(pool)) + 1):
            maxr = min(k - n, len(side))
            initial = c + n * (w[end] - w[u])
            for p, g, _ in two_outlets(v, u, t, end, pool, n):
                cost = initial - p * step
                left, right = (lo - cost, hi - cost) if step > 0 else (cost - hi, cost - lo)
                unit = abs(step)
                mn, mx = max(0, -((-left) // unit)), min(maxr, right // unit)
                if mn > mx:
                    continue
                r = min(mx, max(mn, peak))
                tested += 1
                rank = (-z_value - g - prefix[r], cost + r * step, n + r, order, n, p, r)
                if winner is None or rank < winner:
                    winner = rank
    if winner is None:
        raise Infeasible("window contains no assignment")
    minus, cost, change, order, n, p, r = winner
    u, t, end = order
    out = list(z)
    pool = split_order(v, keep, u, t, end)
    for pp, g, mapping in two_outlets(v, u, t, end, pool, n):
        if pp == p:
            for i, x in mapping.items():
                out[i] = x
            break
    for _, i in keep[t, end][:r]:
        out[i] = end
    if (
        sum(row[tier] for row, tier in zip(v, out)) != -minus
        or sum(w[tier] for tier in out) != cost
    ):
        raise ArithmeticError("inconsistent reconstruction")
    if sum(j != other for j, other in zip(z, out)) != change or not lo <= cost <= hi:
        raise ArithmeticError("invalid reconstructed repair")
    return Result(tuple(out), -minus, cost, change, z, c, num, den, edge, (order, n, p, r), tested)


def by_bytes(utilities, base, budget, *, window=False):
    """Price levels cost 258, 520 and 1032 bytes per full group.

    Include the floor for every group plus all fixed costs in base.
    Physical size is base + 2 * result.cost. This does not write a container.
    """
    if type(window) is not bool:
        raise ValueError("window must be a boolean")
    if type(base) is not int or type(budget) is not int or base < 0:
        raise ValueError("integer byte counts required")
    extra = budget - base
    # ceil((extra-511)/2) for the lower endpoint. Do not round up the cap.
    lower = (extra - 510) // 2 if window else None
    return solve(utilities, extra // 2, lower)
