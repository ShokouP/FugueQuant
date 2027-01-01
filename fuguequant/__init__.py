"""FugueQuant portable weight codec."""

from . import numpy, physics, refine, torch
from .archive import (
    Reader,
    bf16_bits,
    bf16_float,
    decode_group,
    dumps,
    encode_group,
    pack,
    unpack,
)
from .field import FieldReader, decode_field, encode_field, pack_field, plan_field, plan_field_shape
from .io import ArchiveReader, open
from .layout import Layout
from .matrix import CompressedMatrix, bind_packets
from .numpy import decode, encode
from .planner import Plan, parse_size
from .sdk import SourcePlan, compress, decompress, plan, plan_specs
from .torch import load_into, load_state_dict
from .transformers import from_pretrained
from .verify import inspect, verify

__version__ = "0.3.0"
__sdk_version__ = "0.2"
__all__ = [
    "ArchiveReader",
    "CompressedMatrix",
    "FieldReader",
    "Layout",
    "Plan",
    "Reader",
    "SourcePlan",
    "bf16_bits",
    "bf16_float",
    "bind_packets",
    "compress",
    "decode",
    "decode_field",
    "decode_group",
    "decompress",
    "dumps",
    "encode",
    "encode_field",
    "encode_group",
    "from_pretrained",
    "inspect",
    "load_into",
    "load_state_dict",
    "numpy",
    "open",
    "pack",
    "pack_field",
    "parse_size",
    "physics",
    "plan",
    "plan_field",
    "plan_field_shape",
    "plan_specs",
    "refine",
    "torch",
    "unpack",
    "verify",
]
