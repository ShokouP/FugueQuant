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


def first_group(local=None):
    """Verify the selected packet before decoding. Does not check the rest of the file."""
    if local is None:
        req = Request(URL, headers={"Range": f"bytes={START}-{END}", "Accept-Encoding": "identity"})
        with urlopen(req, timeout=30) as response:
            expected = f"bytes {START}-{END}/{SIZE}"
            if response.status != 206 or response.headers.get("Content-Range") != expected:
                raise RuntimeError("Exact HTTP range unavailable. Stopping before reading the body.")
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
    return decode_group(packet, 64)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Use an existing 12.70 GB archive offline.")
    values = first_group(parser.parse_args().local)
    print(f"{KEY}  |  expert 0, rows 0 and 1")
    print(f"{LENGTH} bytes -> {values.size:,} reconstructed weights")
    print(values[:8])
