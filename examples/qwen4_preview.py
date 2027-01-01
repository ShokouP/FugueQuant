"""Read one Qwen4 expert packet on CPU, either from a local .fq file or over HTTPS."""

from hashlib import sha256
from pathlib import Path
from urllib.request import Request, urlopen

from fuguequant import decode_group

REPO = "Shokou1/Qwen4-35B-A3B-FugueQuant"
REV = "ba99582d20da530502116fa275285b6fdfcdcc92"
FILENAME = "qwen4-35b-a3b-12.70GB.fq"
URL = f"https://huggingface.co/{REPO}/resolve/{REV}/{FILENAME}"
KEY = "model.language_model.layers.0.mlp.experts.down_proj"
SIZE = 12_702_368_916
# First d=64 group of expert 0, derived from Reader(...).runs[KEY][0].offset.
START, LENGTH = 538_226_944, 258
END = START + LENGTH - 1
DIGEST = "663542c0027f5ff6d5851c1eff79b987e8c17f593233d65cda9636a7fc6db389"


def first_packet(local=None, *, packet_file=None):
    """Verify one public packet without loading any other expert weights."""
    if packet_file is not None:
        if local is not None:
            raise ValueError("Choose one input source.")
        with Path(packet_file).open("rb") as stream:
            packet = stream.read(LENGTH + 1)
    elif local is None:
        req = Request(URL, headers={"Range": f"bytes={START}-{END}", "Accept-Encoding": "identity"})
        with urlopen(req, timeout=30) as response:
            expected = f"bytes {START}-{END}/{SIZE}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise RuntimeError(
                    "Exact HTTP range unavailable. Stopping before reading the body."
                )
            packet = response.read(LENGTH)
    else:
        path = Path(local)
        if path.stat().st_size != SIZE:
            raise ValueError(f"Expected the {FILENAME} archive.")
        with path.open("rb") as stream:
            stream.seek(START)
            packet = stream.read(LENGTH)
    if len(packet) != LENGTH or sha256(packet).hexdigest() != DIGEST:
        raise ValueError("The expert packet failed its length or SHA-256 check.")
    return packet


def first_group(local=None):
    """Verify the selected packet before decoding. Does not check the rest of the file."""
    return decode_group(first_packet(local), 64)


def show_products(packet, library=None):
    import numpy as np

    from fuguequant import bind_packets
    from fuguequant.native import Native

    backend = Native(library) if library is not None else None
    rows = bind_packets(packet, 64, (2, 512), backend=backend)
    print(f"Retained {rows.nbytes} packet bytes for two rows of 512 weights")
    queries = [np.ones(512, dtype="f4"), np.linspace(-1, 1, 512, dtype="f4")]
    for label, vector in zip(("ones", "ramp"), queries, strict=True):
        print(label, rows @ vector)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--local", type=Path, help="Use an existing 12.70 GB archive offline.")
    source.add_argument("--packet", type=Path, help="Read a saved 258-byte first packet offline.")
    parser.add_argument("--matvec", action="store_true", help="Run two queries on the same bytes.")
    parser.add_argument("--library", type=Path, help="Trusted local CPU library for --matvec.")
    args = parser.parse_args()
    if args.library is not None and not args.matvec:
        parser.error("--library requires --matvec")
    packet = first_packet(args.local, packet_file=args.packet)
    print(f"{KEY}  |  expert 0, rows 0 and 1")
    if args.matvec:
        show_products(packet, args.library)
    else:
        values = decode_group(packet, 64)
        print(f"{LENGTH} bytes -> {values.size:,} reconstructed weights")
        print(values[:8])
