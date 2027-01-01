"""Optional, application-directed editing of existing FQ packets.

Selection vectors contain just the requested (unpadded) positions. Keep other
coordinates fixed in your objective, e.g. via Selection.scatter. Scoring uses
the portable FP32 decoder followed by FP64 arithmetic. Targets and callbacks
are local to the encoder and never serialized.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ._neighbors import Move, _index, _move, decode_packets, lift_neighbors, neighbor_batches
from ._packets import Packet, Selection, _frozen, _real, select, verify_changes
from .layout import need

__all__ = [
    "Move",
    "Packet",
    "Quadratic",
    "Round",
    "Selection",
    "assess",
    "decode_packets",
    "lift_neighbors",
    "neighbor_batches",
    "refit_gains",
    "select",
    "sweep",
    "try_gains",
    "try_moves",
    "verify_changes",
]


def _number(value, name):
    a = _real(value, name)
    need(a.ndim == 0, f"{name} must be a scalar")
    return float(a)


class Quadratic:
    """Weighted coordinate SSE plus ||projections @ y - totals||² over a flat selection.

    Each projection is one row. Absorb any desired nonnegative penalty factor
    by scaling both the row and its total by the square root of that factor.
    If totals is omitted it defaults to the projections of the uncompressed target.
    Set a zero diagonal for a pure observable correction.
    """

    __slots__ = ("projections", "target", "totals", "weights")

    def __init__(self, target, *, weights=1.0, projections=None, totals=None):
        a = _real(target, "target")
        need(a.ndim == 1 and a.size > 0, "expected a nonempty flat target")
        self.target = _frozen(a)
        w = np.broadcast_to(_real(weights, "weights"), a.shape)
        need((w >= 0).all(), "negative weight")
        self.weights = _frozen(w)
        if projections is None:
            need(totals is None, "totals require projections")
            p = np.empty((0, a.size))
        else:
            p = _real(projections, "projections")
            need(
                p.ndim == 2 and p.shape[1] == a.size and p.shape[0] > 0,
                "expected a matrix of projection rows",
            )
        self.projections = _frozen(p)
        if totals is None:
            with np.errstate(over="raise", invalid="raise"):
                totals = p @ a
        b = _real(totals, "totals")
        need(b.shape == (len(p),), "one total per row required")
        self.totals = _frozen(b)

    def __call__(self, values):
        x = _real(values, "values")
        need(x.shape == self.target.shape, "objective length mismatch")
        with np.errstate(over="raise", invalid="raise"):
            e = x - self.target
            r = self.projections @ x - self.totals
            return _number((self.weights * e) @ e + r @ r, "quadratic objective")

    def _scores(self, x, move, residual):
        s = move.positions
        change = move.delta
        # Rank contribution uses the current residual, including all other packets.
        z = change @ self.projections[:, s].T
        return (change * (change + 2 * (x[s] - self.target[s]))) @ self.weights[s] + (
            z * (z + 2 * residual)
        ).sum(axis=1)

    def scores(self, current, move):
        """Local changes in the exact quadratic in real arithmetic, for a custom score hook."""
        x = _real(current, "current")
        need(x.shape == self.target.shape, "objective length mismatch")
        need(
            isinstance(move, Move) and np.array_equal(move.values[0], x[move.positions]),
            "stale move",
        )
        with np.errstate(over="raise", invalid="raise"):
            return _real(self._scores(x, move, self.projections @ x - self.totals), "local losses")


@dataclass(frozen=True, slots=True, eq=False)
class Round:
    """An all-or-nothing step. selection always represents the actual accepted state."""

    selection: Selection
    accepted: bool
    reason: str
    before: float
    trial: float
    visits: int
    candidates: int
    updates: int
    stopped: str | None

    @property
    def after(self):
        return self.trial if self.accepted else self.before


def _decision(original, proposal, objective, guard, *, visits, candidates, updates, stopped=None):
    need(callable(objective) and (guard is None or callable(guard)), "invalid acceptance callbacks")
    before = _frozen(original.decode())
    after = _frozen(proposal.decode())
    old = _number(objective(before), "objective")
    new = _number(objective(after), "objective")
    reason = "improved" if new < old else "no decrease"
    if reason == "improved" and guard is not None:
        allowed = guard(before, after)
        need(isinstance(allowed, (bool, np.bool_)), "guard must return a boolean")
        if not allowed:
            reason = "guard"
    accepted = reason == "improved"
    return Round(
        proposal if accepted else original,
        accepted,
        reason,
        old,
        new,
        visits,
        candidates,
        updates,
        stopped,
    )


def try_gains(view, gains, objective, *, guard=None):
    """Accept user-supplied gains jointly only after decoding the stored FP16 trial."""
    proposal = view.with_gains(gains)
    changed = sum(p.data != q.data for p, q in zip(view.packets, proposal.packets, strict=True))
    return _decision(
        view, proposal, objective, guard, visits=len(view.packets), candidates=1, updates=changed
    )


def assess(view, proposal, objective, *, guard=None):
    """Check a composite proposal against the initial selection as a single round.

    This can gate a sequence of gain fits and scans with an expensive physical
    objective. A rejected proposal returns the exact input state, even when
    the intermediate steps were accepted by their own surrogates.
    """
    need(isinstance(view, Selection) and isinstance(proposal, Selection), "expected selections")
    need(
        view.source_sha256 == proposal.source_sha256
        and len(view.packets) == len(proposal.packets)
        and all(
            a.offset == b.offset and a.original == b.original
            for a, b in zip(view.packets, proposal.packets, strict=True)
        ),
        "expected the same source and ordered packets",
    )
    updated = view._updated(p.data for p in proposal.packets)
    changed = sum(a.data != b.data for a, b in zip(view.packets, updated.packets, strict=True))
    return _decision(
        view, updated, objective, guard, visits=len(view.packets), candidates=1, updates=changed
    )


def try_moves(view, choices, objective, *, guard=None):
    """Apply (selection packet, word, choice) triples, then check them jointly.

    Choice numbers index a Move from this view, with 0 preserving the word.
    Each word may occur at most once. Adjacent d16 words may both be chosen.
    Their decoded deltas must not be added to predict the exact final state.
    """
    raw = [bytearray(p.data) for p in view.packets]
    seen = set()
    changes = 0
    for packet, word, choice in choices:
        i = _index(packet, len(raw))
        j = _index(word, view.packets[i].words)
        need((i, j) not in seen, "duplicate word choice")
        seen.add((i, j))
        move = view.neighbors(i, j)
        k = _index(choice, len(move.codes))
        if k:
            raw[i][j * 16 : j * 16 + 16] = move.code(k)
            changes += 1
    proposal = view._updated(bytes(v) for v in raw)
    return _decision(
        view, proposal, objective, guard, visits=len(seen), candidates=1, updates=changes
    )


def refit_gains(view, loss, *, objective=None, guard=None, passes=16):
    """Fit the selected gains for fixed indices, then check the actual decoded proposal.

    loss is a Quadratic. Solve a bounded coordinate approximation using
    unit-gain readbacks. The small projection matrix is reduced by packet.
    No positions-by-packets or packets-by-packets matrix is materialized.
    FP rounding and the finite pass limit make this a proposal, not an
    optimality certificate. An optional callable objective controls acceptance.
    """
    need(
        isinstance(loss, Quadratic) and len(loss.target) == view.count,
        "expected a matching Quadratic",
    )
    need(type(passes) is int and 1 <= passes <= 4096, "invalid fitting pass count")
    starts = np.array([p.pos for p in view.packets], dtype=np.intp)
    z = view.decode(unit_gain=True)
    g = view.gains
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        diag = np.add.reduceat(loss.weights * z * z, starts)
        rhs = np.add.reduceat(loss.weights * z * loss.target, starts)
        p = np.empty((len(g), len(loss.projections)), dtype=np.float64)
        for i, row in enumerate(loss.projections):
            p[:, i] = np.add.reduceat(row * z, starts)
        curvature = diag + np.einsum("ij,ij->i", p, p)
        need(np.isfinite(curvature).all() and np.isfinite(rhs).all(), "invalid normal equations")
        if not p.shape[1]:
            np.divide(rhs, diag, out=g, where=diag > 0)
            np.clip(g, 0, 65504, out=g)
        else:
            for _ in range(passes):
                residual = g @ p - loss.totals
                moved = False
                for i in range(len(g)):
                    if curvature[i] == 0:
                        continue
                    # Minimize over this gain with all others fixed, then
                    # update the joint observable residual in O(number of rows).
                    slope = rhs[i] - diag[i] * g[i] - p[i] @ residual
                    proposal = g[i] + slope / curvature[i]
                    need(math.isfinite(proposal), "invalid gain update")
                    proposed = min(65504.0, max(0.0, float(proposal)))
                    if proposed != g[i]:
                        residual += (proposed - g[i]) * p[i]
                        g[i] = proposed
                        moved = True
                if not moved:
                    break
    return try_gains(view, g, loss if objective is None else objective, guard=guard)


def _exact_scores(current, move, objective):
    scores = []
    for values in move.values:
        trial = current.copy()
        trial[move.positions] = values
        trial.flags.writeable = False
        scores.append(_number(objective(trial), "candidate objective"))
    return np.array(scores)


def sweep(view, objective, *, score=None, guard=None, order="both", max_words=None, seconds=None):
    """Scan short words, then accept or discard the entire scan on fresh readback.

    objective(flat_values) returns a finite scalar to minimize. An optional
    score(current, move) returns a finite vector, one entry per legal choice.
    score may also be a Quadratic surrogate. The incumbent wins ties. If
    score is omitted, a Quadratic uses its local delta formula and any other
    objective is evaluated on a full copy per candidate.

    max_words bounds visits (forward and reverse count separately). seconds
    is a soft cap checked between visits. Final verification always runs.
    Only d16/32 words are scanned. Gains stay fixed.
    """
    need(callable(objective) and (guard is None or callable(guard)), "invalid acceptance callbacks")
    need(order in ("forward", "reverse", "both"), "invalid scan order")
    need(max_words is None or (type(max_words) is int and max_words >= 0), "invalid word budget")
    if seconds is not None:
        seconds = _number(seconds, "time budget")
        need(seconds >= 0, "negative time budget")
    if score is None and type(objective) is Quadratic:
        score = objective
    fast = type(score) is Quadratic
    need(fast or not isinstance(score, Quadratic), "pass subclass.scores as the scoring callback")
    need(score is None or callable(score), "invalid candidate scoring callback")
    if fast:
        need(len(score.target) == view.count, "score length mismatch")
    working = view.decode()
    current = np.frombuffer(memoryview(working).toreadonly(), dtype=np.float64)
    raw = [bytearray(p.data) for p in view.packets]
    if fast:
        residual = score.projections @ working - score.totals
    count = candidates = updates = 0
    deadline = None if seconds is None else time.monotonic() + seconds
    stopped = None
    for reverse in (False, True) if order == "both" else (order == "reverse",):
        ids = range(len(raw))
        for i in reversed(ids) if reverse else ids:
            p = view.packets[i]
            if p.d >= 64:
                continue
            slots = range(p.words)
            for j in reversed(slots) if reverse else slots:
                if max_words is not None and count >= max_words:
                    stopped = "max_words"
                    break
                if deadline is not None and time.monotonic() >= deadline:
                    stopped = "seconds"
                    break
                # Rebuild from the current word pair. This matters when a d16
                # update shares its Walsh window with the next word.
                move = _move(p, i, raw[i], j)
                need(np.array_equal(current[move.positions], move.values[0]), "stale candidate")
                with np.errstate(over="raise", invalid="raise"):
                    if fast:
                        scores = score._scores(current, move, residual)
                    elif score is None:
                        scores = _exact_scores(current, move, objective)
                    else:
                        scores = score(current, move)
                    scores = _real(scores, "candidate scores")
                    need(scores.shape == (len(move.codes),), "one score per neighbor required")
                    k = int(np.argmin(scores))
                    count += 1
                    candidates += len(scores)
                    if not k:
                        continue
                    raw[i][16 * j : 16 * j + 16] = move.code(k)
                    if fast:
                        residual += score.projections[:, move.positions] @ move.delta[k]
                    working[move.positions] = move.values[k]
                    updates += 1
            if stopped is not None:
                break
        if stopped is not None:
            break
    proposal = view._updated(bytes(v) for v in raw)
    need(np.array_equal(working, proposal.decode()), "incremental readback disagrees with packets")
    return _decision(
        view,
        proposal,
        objective,
        guard,
        visits=count,
        candidates=candidates,
        updates=updates,
        stopped=stopped,
    )
