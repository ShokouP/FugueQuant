"""Build an untrained, one-block Llama GGUF and round-trip it through FQ.

Run from the repository root with python -m examples.gguf_tiny NEW_DIRECTORY.
This example requires the optional gguf package. It reads no model or text.
"""

from __future__ import annotations

import argparse
import json
import string
from hashlib import sha256
from pathlib import Path

import gguf
import numpy as np

import fuguequant as fq
from fuguequant.gguf import GgufSource


def make_template(path):
    """Create a complete synthetic SentencePiece-style vocabulary and Llama graph."""
    tokens = [
        "<unk>",
        "<s>",
        "</s>",
        *(f"<0x{i:02X}>" for i in range(256)),
        "▁",
        *string.ascii_lowercase,
        ".",
        "?",
    ]
    # GGUF token types for unknown, control, byte fallback, and normal tokens.
    types = [2, 3, 3] + [6] * 256 + [1] * (len(tokens) - 259)
    d, ffn, heads = 256, 1024, 4
    shapes = {
        "token_embd.weight": (len(tokens), d),
        "output_norm.weight": (d,),
        "output.weight": (len(tokens), d),
        "blk.0.attn_norm.weight": (d,),
        "blk.0.attn_q.weight": (d, d),
        "blk.0.attn_k.weight": (d, d),
        "blk.0.attn_v.weight": (d, d),
        "blk.0.attn_output.weight": (d, d),
        "blk.0.ffn_norm.weight": (d,),
        "blk.0.ffn_gate.weight": (ffn, d),
        "blk.0.ffn_up.weight": (ffn, d),
        "blk.0.ffn_down.weight": (d, ffn),
    }
    rng = np.random.default_rng(173)
    writer = gguf.GGUFWriter(path, arch="llama")
    try:
        writer.add_name("FugueQuant synthetic Llama")
        writer.add_file_type(1)
        writer.add_context_length(128)
        writer.add_embedding_length(d)
        writer.add_block_count(1)
        writer.add_feed_forward_length(ffn)
        writer.add_head_count(heads)
        writer.add_head_count_kv(heads)
        writer.add_layer_norm_rms_eps(1e-5)
        writer.add_rope_dimension_count(d // heads)
        writer.add_rope_freq_base(10000.0)
        writer.add_vocab_size(len(tokens))
        writer.add_tokenizer_model("llama")
        writer.add_token_list(tokens)
        writer.add_token_types(types)
        writer.add_token_scores([0.0] * len(tokens))
        writer.add_unk_token_id(0)
        writer.add_bos_token_id(1)
        writer.add_eos_token_id(2)
        writer.add_add_bos_token(True)
        for name, shape in shapes.items():
            if len(shape) == 1:
                data = np.ones(shape, dtype=np.float32)
            else:
                data = (rng.standard_normal(shape, dtype=np.float32) * 0.02).astype("<f2")
            writer.add_tensor(name, data)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
    finally:
        writer.close()


def generate(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    template = directory / "template.gguf"
    archive = directory / "weights.fq"
    restored = directory / "restored.gguf"
    make_template(template)
    # All matrix rows contain a whole number of packets. Keep norms raw.
    with GgufSource(template) as src:
        roles = {name: 32 if len(shape) == 2 else 0 for name, (_, shape) in src.specs.items()}
        roles["blk.0.attn_k.weight"] = roles["blk.0.attn_v.weight"] = 16
        roles["blk.0.ffn_down.weight"] = 64
        bill = fq.compress(src, archive, roles=roles)
    fq.verify(archive, expected_sha256=bill["sha256"])
    fq.decompress(archive, restored, template=template, expected_sha256=bill["sha256"])
    return {
        str(path): {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes()).hexdigest()}
        for path in (template, archive, restored)
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(generate(parser.parse_args().directory), indent=2))
