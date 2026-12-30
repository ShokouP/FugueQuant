"""Restore the fixed Mistral 5 Nano Preview FQ archive as logical tensors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import Reader
from .layout import need
from .qwen4 import _restore

SHA256 = "e90cad9386309d81c743b447532d816782012bebaf358935431b5ae8dbc655e6"


def restore(reader, dest, keys=None):
    """Write grouped BF16 experts, BF16 non-experts and raw FP32 values."""
    need(reader.layout.profile == "nano", "expected the Nano archive")
    return _restore(reader, dest, keys=keys)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("destination", type=Path, help="new output directory")
    p.add_argument("--key", action="append", help="restore one named tensor, repeatable")
    p.add_argument("--library", type=Path, help="explicit trusted native decoder")
    args = p.parse_args(argv)
    try:
        backend = None
        if args.library:
            from .native import Native

            backend = Native(args.library)
        with Reader(args.archive, expected_sha256=SHA256, backend=backend) as r:
            result = restore(r, args.destination, keys=args.key)
        print(json.dumps(result, sort_keys=True, indent=2))
        return 0
    except (ValueError, ArithmeticError, KeyError, OSError) as exc:
        print(f"fq-nano: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
