# psse-sav-to-rawx

Pure-Python binary decoder and `.rawx` JSON converter for Siemens PTI PSS/E `.sav` saved case files (supporting **v32.1** and **v33–v36**).

**Zero Siemens Dependencies:** Implemented strictly with the Python standard library (`struct`, `json`, `math`, `cmath`, `pathlib`, `argparse`). It does **not** use, import, load, or call any Siemens `.dll`, `.exe`, `.pyd`, or `psspy` runtime binaries.

## Features

- **Automatic Version Detection:**
  - PSS/E v32.1 (`FuP_pHySPCD%LILL27...`)
  - PSS/E v33–v35 (`FuP_pHySPCD%PTI_SFL_...` / `LILL28`–`LILL30` rev <= 5)
  - PSS/E v35.6+/v36 (`FuP_pHySPCD%PTI_SFL_...` / `LILL3020` rev 6, `.sav` and `.cnv`)
  - Clear version-check error messages if an unsupported or malformed `.sav` version is encountered
- **Single-File & Batch Folder Conversion:** Convert one `.sav` file or an entire folder of `.sav` cases at once.
- **Full `.rawx` Network & Solved `.sav` Results:**
  - Standard v36 `.rawx` tables (`caseid`, `general`–`tysl`, `bus`, `load`, `fixshunt`, `generator`, `acline` with 12 ratings and up to 4 owners, `transformer` 2W/3W, `area`, `zone`, `owner`, `swshunt`, `indmach`, `impcor`, `facts`, `twotermdc`, `vscdc`, `ntermdc*`, `msline`, `iatrans`, `sysswd`, `sub`, `subnode`, `subswd`)
  - Solved `.sav` state (`vr`/`vi`/`vm`/`va`, `pg`/`qg`, `binit`, tap positions) and computed flow/mismatch tables (`plant`, `tr3w_star_bus`, `jumper`, `branch_flow`, `bus_mismatch`, `system_summary`, `solver`)

## Installation

```bash
pip install psse-sav-to-rawx
```

Or from source / GitHub:

```bash
pip install git+https://github.com/DevEN-PS/psse-sav-to-rawx.git
```

## Quick Start

### Interactive Mode

```bash
psse-sav-to-rawx
# or if running from a cloned GitHub repo:
python main.py
```

### Command Line

```bash
# Convert a single .sav file
psse-sav-to-rawx path/to/case.sav

# Convert a single .sav file to a specific .rawx path
psse-sav-to-rawx path/to/case.sav -o path/to/output.rawx

# Batch convert a folder of .sav files into an output folder
psse-sav-to-rawx path/to/sav_folder -o path/to/converted_rawx

# Export compact/minified JSON
psse-sav-to-rawx path/to/case.sav --compact

# Decode binary .sav to raw JSON + v32 .raw and verify against a reference .raw
psse-sav-decode path/to/case.sav --compare-raw path/to/reference.raw
```

### Python API

```python
from pathlib import Path
from psse_sav_to_rawx import decode_sav, build_rawx_from_sav, write_rawx_json

decoded = decode_sav(Path("case.sav"))
rawx_obj = build_rawx_from_sav(decoded)
write_rawx_json(rawx_obj, Path("case.rawx"))
```

## Known Scope Notes

- Transformer `vecgrp` strings are not stored in SFL stream 0 of tested `.sav` files and export as `""`.
- `subterm` (substation equipment terminal mappings) currently exports as an empty table (`0` rows).
- `bus_mismatch` calculates AC bus/branch/shunt/load/generator balances and does not add DC link, FACTS, substation switch, or induction-machine terminal injections.

## License

MIT License — see [`LICENSE`](LICENSE). No Siemens PTI DLLs, EXEs, or proprietary binaries are used or redistributed.
