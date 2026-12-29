"""Check independent stack budgets, including unguarded work at each entry."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_xe_stack import Frame, LIMITS, STACK_BYTES, check, frame_bytes


class XeStackTest(unittest.TestCase):
    def setUp(self):
        self.entry = "L_f0_gen_inline_asm"
        self.cost = frame_bytes("gen_inline_asm")
        self.frames = {
            "kernel": Frame({self.entry}),
            self.entry: Frame({"helper"}, self.cost[0] - 16, self.cost[1] - 16),
            "helper": Frame({self.entry}, 16, 16),
        }

    def test_independent_charges(self):
        check("kernel", self.frames)
        # Both limits must hold even if the other stack has room to spare.
        for key, other in (("scratch", "private"), ("private", "scratch")):
            with self.subTest(key=key):
                frames = self.frames.copy()
                frames["helper"] = Frame({self.entry}, **{key: 32, other: 0})
                with self.assertRaisesRegex(ValueError, "gen_inline_asm"):
                    check("kernel", frames)

    def test_unchecked_entry(self):
        # The root and the first rejected frame still have prologues.
        for i, key in enumerate(("scratch", "private")):
            with self.subTest(key=key):
                root = self.frames["kernel"]
                limit = STACK_BYTES - LIMITS[i] - self.cost[i]
                setattr(root, key, limit)
                check("kernel", self.frames)
                setattr(root, key, limit + 16)
                with self.assertRaisesRegex(ValueError, key + ": root"):
                    check("kernel", self.frames)
                setattr(root, key, 0)


if __name__ == "__main__":
    unittest.main()
