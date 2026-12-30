"""Offline checks on invented component dictionaries."""

import unittest

from fuguequant import Reader
from fuguequant.indextts import COMPONENTS, flatten, wrap


class Components(unittest.TestCase):
    def test_component_keys(self):
        for component in COMPONENTS:
            keys = (
                ("cfm.a", "gpt_layer.a", "length_regulator.a") if component == "s2mel" else ("a",)
            )
            state = {name: i for i, name in enumerate(keys)}
            self.assertEqual(flatten(component, wrap(component, state)), state)
        with self.assertRaises(ValueError):
            wrap("s2mel", {"cfm.weight": 1})

    def test_unpinned_expert_header(self):
        import struct

        with self.assertRaisesRegex(ValueError, "unknown Nano directory"):
            Reader(b"EPATG01\n" + struct.pack("<Q", 2) + b"{}")
