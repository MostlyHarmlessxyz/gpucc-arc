"""Check static instruction counts and call-target boundaries in Xe dumps."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from inspect_xe import count_sites, routines


class XeIsaTest(unittest.TestCase):
    def test_labels_and_calls(self):
        text = """//.kernel entry
//.instCount 6
// B9: [CALL]
(W)     load.ugm.d8u32.a64.ca.ca (8|M0) r4:1 [r2:2]
(f0.1)  call (8|M0) r127.0 L_f1_func
L_f1_func:
        store.ugm.d32x8t.a32 (1|M0) ss[a0.2][r126:1] r7:1 // spill to FP[0*32]
block:
        sync.nop null
        call (8|M0) r5.2 helper
helper:
        load.ugm.d32x8t.a32 (1|M0) r9:1 ss[a0.2][r126:1] // fill from FP[0*32]
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "entry.asm"
            path.write_text(text)
            kernel, labels = routines(path)
            with path.open() as stream:
                total, groups, starts = count_sites(stream, kernel, labels)
        self.assertEqual(total["insn"], 6)
        self.assertEqual(groups["entry"], dict(insn=2, load=1, byte=1, stack=1))
        self.assertEqual(groups["L_f1_func"], dict(insn=3, store=1, spill=1, sync=1, local=1))
        self.assertEqual(groups["helper"], dict(insn=1, load=1, fill=1))
        self.assertEqual(starts, {"entry": 1, "L_f1_func": 6, "helper": 11})

    def test_incomplete_dump(self):
        with self.assertRaisesRegex(ValueError, "expected 2"):
            count_sites(["//.instCount 2", "ret (8|M0) r127.0"], "entry", {"entry"})
        with self.assertRaisesRegex(ValueError, "missing targets"):
            count_sites(["//.instCount 1", "call (8|M0) r127.0 f"], "entry", {"entry", "f"})


if __name__ == "__main__":
    unittest.main()
