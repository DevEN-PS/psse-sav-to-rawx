#!/usr/bin/env python3
"""Top-level launcher for running the GitHub repo directly (`python main.py`)."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from psse_sav_to_rawx.converter import main

if __name__ == "__main__":
    main()
