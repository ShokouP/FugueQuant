"""Commands for the SDK and shared helpers for the v0.2 CLI."""

from __future__ import annotations

import json
from pathlib import Path

from .layout import need
from .planner import Plan
from .sdk import compress, decompress, plan
from .verify import inspect, verify


def _network(parser, *, checkpoint=False, archive=True):
    parser.add_argument("--revision", default="main", help="Hub branch, tag or full commit SHA")
    parser.add_argument("--timeout", type=float, default=30, help="HTTP timeout in seconds")
    if checkpoint:
        parser.add_argument("--subfolder", default="", help="Hub folder containing the checkpoint")
    if archive:
        parser.add_argument("--s3-region", default="us-east-1", help="public S3 bucket region")
        parser.add_argument("--s3-version-id", help="pin a specific S3 object version")


def _limits(parser):
    parser.add_argument("--budget", "--bytes", dest="budget", help="whole bytes, 480MB or 4GiB")
    parser.add_argument("--fields", type=int, help="optional simultaneous field limit")
    parser.add_argument("--profile", choices=("standard", "qm41"), default="standard")
    parser.add_argument("--roles", type=Path, help="JSON map from tensor names to roles")


def extend_plan(parser, limits):
    limits.add_argument("--budget", help="FQ file cap, e.g. 480MB or 8GiB")
    parser.add_argument("--next", action="store_true", help="show the next group and its price")
    _network(parser, checkpoint=True)


def add_commands(sub):
    p = sub.add_parser("compress", help="encode a checkpoint, public model ID or array")
    p.add_argument("input", help="local path, owner/repo, or hf://owner/repo")
    p.add_argument("-o", "--output", required=True, type=Path, help="new .fq file")
    _limits(p)
    _network(p, checkpoint=True, archive=False)
    p.add_argument("--header-sha256", help="require the planned header digest before encoding")
    p.add_argument("--library", type=Path, help="explicit trusted CPU library")
    p = sub.add_parser("decompress", help="restore to safetensors, a sharded folder, NPZ or NPY")
    p.add_argument("input", help=".fq path, HTTPS, s3://bucket/key or hf://owner/repo/file.fq")
    p.add_argument("-o", "--output", required=True, type=Path, help="new file or directory")
    p.add_argument("--max-shard-size", help="safetensors shard payload target, e.g. 1GiB")
    p.add_argument("--graph", type=Path, help="local ONNX graph template for .onnx output")
    p.add_argument("--external-data", action="store_true", help="write an ONNX data sidecar")
    p.add_argument("--template", type=Path, help="matching floating GGUF template")
    p.add_argument(
        "--private-gguf",
        action="store_true",
        help="private FQ wire types for the patched CPU backend only",
    )
    p.add_argument("--sha256", help="trusted digest of the complete FQ archive")
    _network(p)
    for name, desc in (
        ("locate", "locate a flat 1,024-value group"),
        ("threshold", "find the archive-wide thresholds for a group"),
        ("next", "identify the group changed by one more path step"),
    ):
        p = sub.add_parser(name, help=desc)
        p.add_argument("input", help="checkpoint, public model ID, .fq path or HTTPS .fq")
        if name != "next":
            p.add_argument("name", help="tensor name")
            p.add_argument("--group", type=int, default=0, help="flat group index, zero-based")
        _limits(p)
        _network(p, checkpoint=True)


def _distinct(pairs):
    data = dict(pairs)
    need(len(data) == len(pairs), "duplicate role name")
    return data


def run(args, bpw_cap):
    action = args.action
    opts = {"revision": args.revision, "timeout": args.timeout}
    if action != "compress":
        opts.update(s3_region=args.s3_region, s3_version_id=args.s3_version_id)
    if action in ("inspect", "verify", "decompress"):
        opts.update(expected_sha256=args.sha256)
        if action == "inspect":
            return inspect(args.input, verbose=args.verbose, **opts)
        if action == "verify":
            return verify(args.input, backend=args.backend, **opts)
        return decompress(
            args.input,
            args.output,
            max_shard_size=args.max_shard_size,
            graph=args.graph,
            external_data=args.external_data,
            template=args.template,
            private_gguf=args.private_gguf,
            **opts,
        )

    roles = None
    if args.roles is not None:
        roles = json.loads(args.roles.read_text(encoding="utf-8-sig"), object_pairs_hook=_distinct)
        need(isinstance(roles, dict), "roles must be a JSON object")
    opts.update(
        subfolder=args.subfolder,
        roles=roles,
        field_cap=args.fields,
        profile=args.profile,
        budget=args.budget,
    )
    if action == "compress":
        backend = None
        if args.library is not None:
            from .native import Native

            backend = Native(args.library)
        return compress(
            args.input,
            args.output,
            backend=backend,
            expected_header_sha256=args.header_sha256,
            **opts,
        )

    if action == "plan" and args.cap is not None:
        opts["budget"] = args.cap
    chosen = plan(args.input, **opts)
    if action == "plan":
        if args.bpw is not None:
            preflight = chosen.receipt()
            cap = bpw_cap(args.bpw, preflight["positions"])
            chosen = Plan(chosen.layout, budget=cap, field_cap=args.fields)
            result = chosen.receipt()
            for key in (
                "source_bytes",
                "storage_view_bytes",
                "aliases",
                "repo_id",
                "commit",
                "http",
                "stored_step",
                "stored_bytes",
            ):
                if key in preflight:
                    result[key] = preflight[key]
            if "stored_step" in result:
                result["hypothetical"] = result["stored_step"] != result["step"]
        else:
            result = chosen.receipt()
        if args.next:
            result["next_upgrade"] = chosen.next_upgrade()
        return result
    if action == "next":
        return {"feasible": chosen.feasible, "next_upgrade": chosen.next_upgrade()}
    if action == "locate":
        need(
            not getattr(chosen, "hypothetical", False),
            "hypothetical placement: omit --budget and --fields for the stored offset",
        )
        return chosen.locate(args.name, args.group)
    return chosen.upgrade_threshold(args.name, args.group)


def main(argv=None):
    from .__main__ import main as dispatch

    return dispatch(argv)


if __name__ == "__main__":
    raise SystemExit(main())
