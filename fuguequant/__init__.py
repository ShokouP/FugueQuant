"""FugueQuant portable weight codec."""

from . import physics
from .archive import (
    Reader,
    bf16_bits,
    bf16_float,
    decode_group,
    dumps,
    encode_group,
    pack,
    plan,
    unpack,
)
from .field import FieldReader, decode_field, encode_field, pack_field, plan_field, plan_field_shape
from .layout import Layout
from .matrix import CompressedMatrix, bind_packets

__version__ = "0.3.0.dev1"
__all__ = [
    "CompressedMatrix",
    "FieldReader",
    "Layout",
    "Reader",
    "bf16_bits",
    "bf16_float",
    "bind_packets",
    "decode_field",
    "decode_group",
    "dumps",
    "encode_field",
    "encode_group",
    "pack",
    "pack_field",
    "physics",
    "plan",
    "plan_field",
    "plan_field_shape",
    "unpack",
]
