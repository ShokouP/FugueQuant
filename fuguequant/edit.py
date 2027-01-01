"""Command-line gain fitting, short-word search and byte auditing on existing local .fq files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import refine as rf
from .layout import need


def _unique(pairs):
    mapping = {}
    for key, item in pairs:
        need(key not in mapping, "duplicate name in selection")
        mapping[key] = item
    return mapping


def _load(path, allowed, required):
    archive = np.load(path, allow_pickle=False)
    need(isinstance(archive, np.lib.npyio.NpzFile), "expected a named .npz file")
    with archive:
        keys = set(archive.files)
        need(
            len(keys) == len(archive.files) and required <= keys <= allowed,
            "unexpected .npz arrays",
        )
        return {name: archive[name] for name in keys}


def _make_parser():
    parser = argparse.ArgumentParser(
        prog="python -m fuguequant.edit",
        description="Apply offline, user-directed edits. Output always uses the source FQ layout.",
    )
    commands = parser.add_subparsers(dest="op", required=True)
    for name, help_text in [
        ("inspect", "list selected packets and the order of the fitting vector"),
        ("audit", "compare a candidate with the source and reject changes outside the allowlist"),
        ("gains", "set literal FP16 gains from a named .npz array"),
        ("fit", "jointly fit selected gains for a supplied quadratic"),
        ("scan", "search legal short words with fixed gains for a supplied quadratic"),
    ]:
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("source", type=Path, help="local source archive")
        sub.add_argument(
            "selection", type=Path, help="JSON mapping names to ordered packet indices or null"
        )
        sub.add_argument("--sha256", help="expected source digest")
        if name == "audit":
            sub.add_argument("candidate", type=Path)
            sub.add_argument("--policy", default="gains", choices=("gains", "words", "both"))
            sub.add_argument("--output-sha256", help="expected candidate digest")
        elif name != "inspect":
            fields = (
                "gains" if name == "gains" else "target and optional weights, projections, totals"
            )
            sub.add_argument("arrays", type=Path, help=f"trusted numeric .npz with {fields}")
            sub.add_argument("output", type=Path, help="new destination, must not exist")
        if name == "fit":
            sub.add_argument("--passes", type=int, default=16)
        if name == "scan":
            sub.add_argument("--order", default="both", choices=("forward", "reverse", "both"))
            sub.add_argument("--max-words", type=int)
            sub.add_argument("--seconds", type=float, help="soft time limit for the scan loop")
    return parser


def _run(args):
    packets = json.loads(args.selection.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique)
    if args.op == "audit":
        return rf.verify_changes(
            args.source,
            args.candidate,
            packets,
            policy=args.policy,
            expected_sha256=args.sha256,
            expected_output_sha256=args.output_sha256,
        )
    view = rf.select(args.source, packets, expected_sha256=args.sha256)
    if args.op == "inspect":
        return {
            "source_sha256": view.source_sha256,
            "bytes": view.size,
            "positions": view.count,
            "packets": [
                {
                    k: getattr(p, k)
                    for k in (
                        "key",
                        "index",
                        "d",
                        "start",
                        "count",
                        "pos",
                        "offset",
                        "gain_offset",
                        "gain",
                    )
                }
                for p in view.packets
            ],
        }

    extra = {}
    if args.op == "gains":
        a = _load(args.arrays, {"gains"}, {"gains"})
        result = view.with_gains(a["gains"])
    else:
        a = _load(args.arrays, {"target", "weights", "projections", "totals"}, {"target"})
        loss = rf.Quadratic(**a)
        if args.op == "fit":
            step = rf.refit_gains(view, loss, passes=args.passes)
        else:
            step = rf.sweep(
                view, loss, order=args.order, max_words=args.max_words, seconds=args.seconds
            )
        result = step.selection
        extra["round"] = {
            k: getattr(step, k)
            for k in (
                "accepted",
                "reason",
                "before",
                "trial",
                "after",
                "visits",
                "updates",
                "candidates",
                "stopped",
            )
        }
    receipt = result.write(args.output, gains_only=args.op != "scan")
    return {**receipt, **extra}


def main(argv=None):
    parser = _make_parser()
    args = parser.parse_args(argv)
    try:
        report = _run(args)
    except (ValueError, TypeError, KeyError, ArithmeticError, OSError) as err:
        parser.error(str(err))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
