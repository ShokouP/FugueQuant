"""Standalone Allocation V2 integer solver. Separate from the archive's prefix policy."""

from .solver import Infeasible, Result, by_bytes, solve

__all__ = ["Infeasible", "Result", "by_bytes", "solve"]
