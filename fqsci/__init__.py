"""Small CPU science profiles on top of the unchanged FQ standard archive."""

from fuguequant import __version__ as __version__

from ._frame import Field
from .codec import DATA, LEVELS, META, Prepared, inspect, reconstruct
from .operators import MODES
from .profiles import dumps, loads, prepare

__all__ = [
    "DATA",
    "LEVELS",
    "META",
    "MODES",
    "Field",
    "Prepared",
    "dumps",
    "inspect",
    "loads",
    "prepare",
    "reconstruct",
]
