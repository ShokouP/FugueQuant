"""Offline check of separately supplied small evidence. Does not fetch weights."""

import argparse
import json
import struct
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import fuguequant as fq
from fuguequant.safetensors import SafeSource


def check(test, what):
    if not test:
        raise ValueError(what)


def replay(folder):
    header = (folder / "qm41.header").read_bytes()
    digest = "f65eda2bbc83e01f4b974dbcbba48864ee9eabc41cd3edd1981de0dcc97784dc"
    check(sha256(header).hexdigest() == digest, "directory digest")
    magic, stored, length = struct.unpack("<4sIQ", header[:16])
    check(magic == b"QM41" and length + 16 == len(header), "directory")
    layout = fq.Layout(json.loads(header[16:]), "qm41")
    current = fq.Plan(layout, step=stored)
    check(current.actual_bytes == 12702368916, "source bytes")
    key = "model.language_model.layers.0.mlp.experts.down_proj"
    pos = current.locate(key, group=0)
    check((pos["offset"], pos["size"], pos["d"]) == (538226944, 258, 64), "group address")
    packet = (folder / "packet258.bin").read_bytes()
    check(
        sha256(packet).hexdigest()
        == "663542c0027f5ff6d5851c1eff79b987e8c17f593233d65cda9636a7fc6db389",
        "group digest",
    )
    values = fq.decode_group(packet, pos["d"])
    check(values.size == 1024, "group length")

    # Re-plan the same directory. This does not read the 23.81 GB file.
    p = fq.plan(layout, budget=23810898668)
    nxt = p.next_upgrade()
    check(nxt is not None and p.actual_bytes == 23810898580, "planned bytes")
    check((p.remaining_bytes, p.next_upgrade_bytes, p.additional_bytes) == (88, 262, 174), "cost")
    name, group = nxt["name"], nxt["group"]
    check(name.endswith(".shard_96.weight") and group == 11350, "event")
    check(p.upgrade_threshold(name, group) == nxt, "inverse")
    threshold = nxt["next"]["bytes"]
    check(threshold == 23810898842, "threshold")
    for cap, d in ((threshold - 1, 64), (threshold, 32)):
        check(fq.plan(layout, budget=cap).locate(name, group)["d"] == d, "threshold boundary")

    tiny = folder / "tiny-bert.fq"
    checksum = "7c32d91151d21709b674fcb29310ed1e4a3642deb709abf2b2089141e60ff5aa"
    audit = fq.verify(tiny, expected_sha256=checksum)
    check(audit["ledger_checked"] and tiny.stat().st_size == 219641, "tiny model")
    with TemporaryDirectory() as temp:
        output = Path(temp) / "shards"
        rec = fq.decompress(tiny, output, max_shard_size="100kB")
        check(rec["shards"] == 6 and rec["tensors"] == 100, "shard count")
        with fq.open(tiny) as archive, SafeSource(output) as test:
            check(set(archive) == set(test.specs) and len(test.specs) == 100, "tensor names")
            for key in archive:
                a = archive.tensor(key, native=True)
                check(a.tobytes() == test.read(key, 0, a.size).tobytes(), key)
    return {
        "sdk": fq.__sdk_version__,
        "tiny_model_bytes": tiny.stat().st_size,
        "verified_tensors": rec["tensors"],
        "shards": rec["shards"],
        "checked_group_values": values.size,
        "slack_bytes": p.remaining_bytes,
        "upgrade_bytes": p.next_upgrade_bytes,
        "extra_budget_needed": p.additional_bytes,
        "threshold": threshold,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="offline evidence directory")
    print(json.dumps(replay(parser.parse_args().folder), indent=2))
