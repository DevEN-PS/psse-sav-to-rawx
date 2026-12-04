"""Smoke tests for psse_sav_to_rawx (standard library unittest only)."""

import ast
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import psse_sav_to_rawx
from psse_sav_to_rawx.decoder import _detect_v35_hdr_shift, _unpack_sav_streams, decode_sav


class TestPackageSmoke(unittest.TestCase):
    def test_public_exports(self) -> None:
        for attr in (
            "__version__",
            "decode_sav",
            "export_raw",
            "compare_against_raw",
            "build_rawx_from_sav",
            "write_rawx_json",
        ):
            self.assertTrue(hasattr(psse_sav_to_rawx, attr), f"Missing {attr}")

    def test_no_siemens_binary_imports(self) -> None:
        forbidden = {"psspy", "redirect", "ctypes"}
        for py_file in (SRC / "psse_sav_to_rawx").glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            imported: set[str] = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported.update(alias.name.split(".")[0] for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported.add(node.module.split(".")[0])
            self.assertTrue(imported.isdisjoint(forbidden), f"{py_file.name}: {imported & forbidden}")

    def test_direct_container_detection(self) -> None:
        buf = b"FuP_pHySPCD%LILL27" + b"\x00" * 64
        container, streams = _unpack_sav_streams(buf)
        self.assertEqual(container, "direct")
        self.assertEqual(len(streams), 1)
        self.assertTrue(streams[0].startswith(b"FuP_pHySPCD%LILL27"))

    def test_invalid_sfl_rejected(self) -> None:
        buf = b"FuP_pHySPCD%PTI_SFL_" + b"\x00" * 0x0600
        with self.assertRaises(ValueError):
            _unpack_sav_streams(buf)

    def test_invalid_file_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.sav"
            bad.write_bytes(b"NOT_A_SAV_FILE" + b"\x00" * 64)
            with self.assertRaises(ValueError) as ctx:
                decode_sav(bad)
            self.assertIn("Please check the .sav file version", str(ctx.exception))
            self.assertIn("Supported PSS/E .sav versions", str(ctx.exception))

    def test_lill3020_hdr_shift_detection(self) -> None:
        import struct
        buf = bytearray(0x800)
        buf[0:12] = b"LILL30200000"
        struct.pack_into("<i", buf, 0x24, 6)
        struct.pack_into("<f", buf, 0x40, 5.0)       # blowup_pu shifted +4
        struct.pack_into("<f", buf, 0x40 + 60, 100.0) # sbase shifted +4
        struct.pack_into("<4i", buf, 0xB0, 1, 0, 0, 0) # nbus=1 shifted +4
        struct.pack_into("<i", buf, 0x0768, 101000)   # bus 101 shifted +4
        sh, subrev = _detect_v35_hdr_shift(bytes(buf))
        self.assertEqual(subrev, 6)
        self.assertEqual(sh, 4)


if __name__ == "__main__":
    unittest.main()
