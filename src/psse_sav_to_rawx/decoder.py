#!/usr/bin/env python3
"""Decode PSS/E v32 binary .sav saved case files into JSON and ASCII .raw format.

Empirically verified against PSS/E-32.1 saved cases (little-endian x86 layout).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any


def _align4(offset: int) -> int:
    return (offset + 3) & ~3


def _c_div_inv(yr: float, yi: float) -> tuple[float, float]:
    """Convert negative admittance y = -(1 / Z) = (yr, yi) back to impedance (r, x)."""
    denom = yr * yr + yi * yi
    if denom == 0.0:
        return 0.0, 0.0
    return -yr / denom, yi / denom


def _read_char_array(buf: bytes, offset: int, count: int, width: int) -> tuple[list[str], int]:
    items = [
        buf[offset + i * width : offset + (i + 1) * width].decode("latin1")
        for i in range(count)
    ]
    return items, _align4(offset + count * width)


class SavReader:
    """Sequential cursor for unpacking PSS/E v32 parallel arrays."""

    def __init__(self, data: bytes, offset: int = 0) -> None:
        self.data = data
        self.pos = offset

    def ints(self, count: int) -> tuple[int, ...]:
        vals = struct.unpack_from(f"<{count}i", self.data, self.pos)
        self.pos += 4 * count
        return vals

    def floats(self, count: int) -> tuple[float, ...]:
        vals = struct.unpack_from(f"<{count}f", self.data, self.pos)
        self.pos += 4 * count
        return vals

    def complex64(self, count: int) -> list[tuple[float, float]]:
        vals = struct.unpack_from(f"<{2 * count}f", self.data, self.pos)
        self.pos += 8 * count
        return [(vals[2 * i], vals[2 * i + 1]) for i in range(count)]

    def complex128(self, count: int) -> list[tuple[float, float]]:
        vals = struct.unpack_from(f"<{2 * count}d", self.data, self.pos)
        self.pos += 16 * count
        return [(vals[2 * i], vals[2 * i + 1]) for i in range(count)]

    def uint8s(self, count: int) -> tuple[int, ...]:
        vals = struct.unpack_from(f"<{count}B", self.data, self.pos)
        self.pos = _align4(self.pos + count)
        return vals

    def float_tuples(self, count: int, width: int) -> list[tuple[float, ...]]:
        vals = struct.unpack_from(f"<{width * count}f", self.data, self.pos)
        self.pos += 4 * width * count
        return [vals[i * width : (i + 1) * width] for i in range(count)]

    def int_tuples(self, count: int, width: int) -> list[tuple[int, ...]]:
        vals = struct.unpack_from(f"<{width * count}i", self.data, self.pos)
        self.pos += 4 * width * count
        return [vals[i * width : (i + 1) * width] for i in range(count)]

    def chars(self, count: int, width: int) -> list[str]:
        items, self.pos = _read_char_array(self.data, self.pos, count, width)
        return items

    def raw_bytes(self, count: int) -> bytes:
        chunk = self.data[self.pos : self.pos + count]
        self.pos = _align4(self.pos + count)
        return chunk


def _unpack_sav_streams(data: bytes) -> tuple[str, list[bytes]]:
    """Unwrap PTI_SFL_ stream container if present, otherwise return raw direct bytes."""
    if data[8:20] == b"PCD%PTI_SFL_" or data[0:12] == b"PCD%PTI_SFL_":
        toc_off = 0x0570 if data[8:20] == b"PCD%PTI_SFL_" else 0x0568
        streams: list[bytes] = []
        while toc_off + 12 <= len(data):
            w0, w1, nwords = struct.unpack_from("<3I", data, toc_off)
            if w0 == 0 or w1 == 0:
                break
            byte_off = w1 * 4 + (12 if data[8:20] == b"PCD%PTI_SFL_" else 4)
            payload_start = byte_off + 4
            payload_end = payload_start + nwords * 4
            if payload_end > len(data):
                break
            streams.append(data[payload_start:payload_end])
            toc_off += 12
        if not streams:
            raise ValueError("Invalid or empty PTI_SFL_ stream container")
        return "PTI_SFL_", streams
    return "direct", [data]


SUPPORTED_VERSIONS_MSG = (
    "Supported PSS/E .sav versions: PSS/E v32.1 (PCD%LILL27), "
    "PSS/E v33-v35 (PCD%PTI_SFL_ / LILL28-LILL30 rev<=5), "
    "and PSS/E v35.6+/v36 (PCD%PTI_SFL_ / LILL3020 rev 6)."
)


def _extract_tag_hint(raw_bytes: bytes, s0: bytes | None = None) -> str:
    src = s0 if s0 is not None else raw_bytes
    if src.startswith(b"FuP_pHySPCD%"):
        chunk = src[12:32]
    else:
        chunk = src[:24]
    return chunk.decode("latin1", errors="replace").split("\x00", 1)[0].strip() or repr(src[:16])


def decode_sav(sav_path: Path) -> dict[str, Any]:
    """Decode any supported PSS/E .sav binary file (v32 LILL27 or v33-v36 LILL28..30+ / PTI_SFL_)."""
    raw_bytes = sav_path.read_bytes()
    s0: bytes | None = None
    try:
        container, streams = _unpack_sav_streams(raw_bytes)
        s0 = streams[0]

        # Direct files start with 'FuP_pHySPCD%LILLxx' -> format tag at offset 0x0c ('LILL27...')
        if s0[0x0C:0x12] == b"LILL27" or s0[0x08:0x14] == b"LILL27":
            decoded = _decode_lill27(s0, sav_path)
            decoded["metadata"]["container"] = container
            decoded["metadata"]["file_size_bytes"] = len(raw_bytes)
            return decoded

        tag_str = s0[0x00:0x10].decode("latin1", errors="replace").strip("\x00 ")
        if tag_str.startswith("LILL27"):
            decoded = _decode_lill27(b"FuP_pHySPCD%" + s0, sav_path)
            decoded["metadata"]["container"] = container
            decoded["metadata"]["file_size_bytes"] = len(raw_bytes)
            return decoded

        if tag_str.startswith("LILL"):
            return _decode_lill_v35(s0, streams, sav_path, file_size=len(raw_bytes), container=container)

        if s0[0x0C:0x10] == b"LILL":
            return _decode_lill_v35(s0[0x0C:], streams, sav_path, file_size=len(raw_bytes), container=container)

        raise ValueError(f"Unsupported .sav format: container={container!r}, head={s0[:32]!r}")
    except Exception as exc:
        tag_hint = _extract_tag_hint(raw_bytes, s0)
        raise ValueError(
            f"Unable to decode '{sav_path.name}' (detected header: {tag_hint!r}). "
            f"Please check the .sav file version. {SUPPORTED_VERSIONS_MSG} Details: {exc}"
        ) from exc


def _decode_lill27(data: bytes, sav_path: Path) -> dict[str, Any]:
    """Decode a PSS/E v32 (LILL27) .sav binary file into structured Python dictionaries."""

    # 1. File header (0x0000..0x06d0)
    magic = data[0x00:0x08].decode("latin1")
    format_tag = data[0x08:0x19].decode("latin1")
    timestamp = data[0x19:0x30].decode("latin1")

    hdr_floats = struct.unpack_from("<26f", data, 0x30)
    hdr_ints = struct.unpack_from("<80i", data, 0x98)

    counts = {
        "nbus": hdr_ints[0],       # 0x0098
        "nplant": hdr_ints[1],     # 0x009c
        "ngen": hdr_ints[2],       # 0x00a0
        "nbr": hdr_ints[3],        # 0x00a4
        "ntrf": hdr_ints[4],       # 0x00a8
        "nswsh": hdr_ints[5],      # 0x00ac
        "n2tdc": hdr_ints[6],      # 0x00b0
        "nmtdc": hdr_ints[7],      # 0x00b4
        "nload": hdr_ints[26],     # 0x0100
        "n3w": hdr_ints[30],       # 0x0110
        "nfxsh": hdr_ints[34],     # 0x0120
        "narea": hdr_ints[35],     # 0x0124
        "nzone": hdr_ints[36],     # 0x0128
        "nowner": hdr_ints[37],    # 0x012c
    }

    nbus = counts["nbus"]
    nplant = counts["nplant"]
    ngen = counts["ngen"]
    nbr = counts["nbr"]
    ntrf = counts["ntrf"]
    nswsh = counts["nswsh"]
    nload = counts["nload"]
    n3w = counts["n3w"]
    nfxsh = counts["nfxsh"]
    narea = counts["narea"]
    nzone = counts["nzone"]
    nowner = counts["nowner"]

    title1 = data[0x01d8 : 0x01d8 + 60].decode("latin1").rstrip()
    title2 = data[0x01d8 + 60 : 0x01d8 + 120].decode("latin1").rstrip()
    sbase = hdr_floats[15]  # 100.0 MVA (also hdr_floats[2], hdr_floats[25])
    freqb = hdr_floats[16]  # 50.0 Hz

    cur = SavReader(data, 0x06d0)

    # 2. Bus block 1
    bus_num = cur.ints(nbus)
    bus_ide = cur.ints(nbus)
    bus_v_f32 = cur.complex64(nbus)
    bus_first_load = cur.ints(nbus)

    # 3. Loads
    load_nxt = cur.ints(nload)
    load_pq_ip_yp = cur.float_tuples(nload, 6)
    load_stat = cur.ints(nload)
    load_area = cur.ints(nload)
    load_zone = cur.ints(nload)
    load_owner = cur.ints(nload)
    load_id = cur.chars(nload, 2)
    load_scale_bytes = cur.raw_bytes(nload)

    # 4. Fixed Shunts
    bus_first_fxsh = cur.ints(nbus)
    fxsh_nxt = cur.ints(nfxsh)
    fxsh_stat = cur.ints(nfxsh)
    fxsh_gb = cur.complex64(nfxsh)
    fxsh_id = cur.chars(nfxsh, 2)

    # 5. Bus block 2
    bus_name = cur.chars(nbus, 12)
    bus_basekv = cur.floats(nbus)
    bus_area = cur.ints(nbus)
    bus_zone = cur.ints(nbus)
    bus_owner = cur.ints(nbus)
    bus_num_order = cur.ints(nbus)
    bus_name_order = cur.ints(nbus)
    bus_name_rank = cur.ints(nbus)
    bus_opt_perm = cur.ints(nbus)
    bus_opt_inv = cur.ints(nbus)
    bus_rep = cur.ints(nbus)
    bus_jumper = cur.ints(nbus)
    bus_plant_idx = cur.ints(nbus)

    # 6. Plants (generator buses)
    plant_pg = cur.floats(nplant)
    plant_qg = cur.floats(nplant)
    plant_qmax = cur.floats(nplant)
    plant_qmin = cur.floats(nplant)
    plant_vs = cur.floats(nplant)
    plant_ireg = cur.ints(nplant)
    plant_rmpct = cur.floats(nplant)
    plant_first_gen = cur.ints(nplant)

    # 7. Generators
    gen_nxt = cur.ints(ngen)
    gen_stat = cur.ints(ngen)
    gen_pg = cur.floats(ngen)
    gen_qg = cur.floats(ngen)
    gen_qt = cur.floats(ngen)
    gen_qb = cur.floats(ngen)
    gen_mbase = cur.floats(ngen)
    gen_zsorce = cur.complex64(ngen)
    gen_ztran = cur.complex64(ngen)
    gen_gtap = cur.floats(ngen)
    gen_wmod = cur.ints(ngen)
    gen_wpf = cur.floats(ngen)
    gen_id = cur.chars(ngen, 2)
    gen_pt = cur.floats(ngen)
    gen_pb = cur.floats(ngen)
    gen_sort_idx = cur.ints(ngen)
    gen_unk1 = cur.ints(ngen)
    gen_owner = cur.ints(ngen)
    gen_frac = cur.floats(ngen)

    # 8. Branches & half-branch adjacency
    bus_first_br = cur.ints(nbus)
    br_to_raw = cur.ints(nbr)
    br_nxt_out = cur.ints(nbr)
    br_stat = cur.ints(nbr)
    br_ckt = cur.chars(nbr, 2)

    bus_first_halfbr = cur.ints(nbus)
    br_to = cur.ints(nbr)
    hb_from = cur.ints(nbr)
    hb_nxt_i = cur.ints(nbr)
    hb_nxt_j = cur.ints(nbr)
    hb_seq = cur.ints(nbr)
    hb_to_br = cur.ints(nbr)

    br_y = cur.complex64(nbr)
    br_b_half = cur.floats(nbr)
    br_shunts = cur.float_tuples(nbr, 4)  # (GI, BI, GJ, BJ) or (MAG1, MAG2, 0, 0)
    br_met = cur.ints(nbr)
    br_ratea = cur.floats(nbr)
    br_rateb = cur.floats(nbr)
    br_ratec = cur.floats(nbr)
    br_len = cur.floats(nbr)
    br_seq_idx = cur.ints(nbr)
    br_unk1 = cur.ints(nbr)
    br_owner = cur.ints(nbr)
    br_frac = cur.floats(nbr)
    br_trf_idx = cur.ints(nbr)

    # 9. Transformer windings
    xf_unk_int0 = cur.ints(ntrf)
    xf_windv1 = cur.floats(ntrf)
    xf_windv2 = cur.floats(ntrf)
    xf_ang1_rad = cur.floats(ntrf)
    xf_nomv1 = cur.floats(ntrf)
    xf_nomv2 = cur.floats(ntrf)
    xf_sbase12 = cur.floats(ntrf)
    xf_name = cur.chars(ntrf, 12)
    xf_unk_zero = cur.ints(ntrf)
    xf_y = cur.complex64(ntrf)
    xf_cod1 = cur.ints(ntrf)
    xf_cont1 = cur.ints(ntrf)
    xf_vma1 = cur.floats(ntrf)
    xf_vmi1 = cur.floats(ntrf)
    xf_rma1 = cur.floats(ntrf)
    xf_rmi1 = cur.floats(ntrf)
    xf_cr1 = cur.floats(ntrf)
    xf_ntp1 = cur.ints(ntrf)
    xf_tab1 = cur.ints(ntrf)
    xf_cx1 = cur.floats(ntrf)
    xf_tr3_idx = cur.ints(ntrf)

    # 10. Three-winding transformers
    tr3_buses = cur.int_tuples(n3w, 4)  # (bus1, bus2, bus3, star_bus) 1-based
    tr3_stat = cur.ints(n3w)
    tr3_nonmet_bus = cur.ints(n3w)
    tr3_id = cur.chars(n3w, 2)
    tr3_name = cur.chars(n3w, 12)

    # 11. Switched shunts
    bus_swsh_idx = cur.ints(nbus)
    swsh_flags = cur.ints(nswsh)
    swsh_binit = cur.floats(nswsh)
    swsh_vswhi = cur.floats(nswsh)
    swsh_vswlo = cur.floats(nswsh)
    swsh_swrem = cur.ints(nswsh)
    swsh_rmpct = cur.floats(nswsh)
    swsh_unk = cur.ints(nswsh)
    swsh_n_rows = cur.int_tuples(nswsh, 8)
    swsh_b_rows = cur.float_tuples(nswsh, 8)

    # 12. Area / Zone / Owner (exact size verified for NAREA=NZONE=NOWN=1; see guard)
    area_id = cur.ints(narea)
    area_sort = cur.ints(narea)
    zone_id = cur.ints(nzone)
    owner_id = cur.ints(nowner)
    area_unk1 = cur.ints(narea)
    area_unk2 = cur.ints(narea)
    area_isw = cur.ints(narea)
    area_pdes = cur.floats(narea)
    area_ptol = cur.floats(narea)
    area_name = cur.chars(narea, 12)
    zone_name = cur.chars(nzone, 12)
    owner_name = cur.chars(nowner, 12)
    area_bus_cnt = cur.ints(narea)
    zone_bus_cnt = cur.ints(nzone)
    owner_bus_cnt = cur.ints(nowner)

    # 13. Zero-impedance / jumper branch index table and solved jumper flows, followed by f64 bus voltages
    v64_offset = len(data) - 16 * nbus
    if v64_offset < cur.pos:
        raise ValueError(f"Unexpected file size: cursor {cur.pos} exceeds v64 offset {v64_offset}")
    br_jmp_idx: tuple[int, ...] = (0,) * nbr
    jmp_flows_f32: list[tuple[float, float]] = []
    tail_bytes = v64_offset - cur.pos
    if tail_bytes >= 4 * nbr:
        br_jmp_idx = cur.ints(nbr)
        rem_bytes = v64_offset - cur.pos
        njmp_hdr = hdr_ints[8]
        njmp_avail = rem_bytes // 8
        njmp = njmp_hdr if (0 <= njmp_hdr <= njmp_avail and njmp_hdr >= max(br_jmp_idx, default=0)) else njmp_avail
        if njmp > 0:
            jmp_flows_f32 = cur.complex64(njmp)
    v64_raw = struct.unpack_from(f"<{2 * nbus}d", data, v64_offset)
    bus_v_f64 = [(v64_raw[2 * i], v64_raw[2 * i + 1]) for i in range(nbus)]

    # Build inverse half-branch -> branch mapping
    inv_hb_to_br = [0] * nbr
    for hb_pos, br_1based in enumerate(hb_to_br):
        inv_hb_to_br[br_1based - 1] = hb_pos

    star_bus_set = {row[3] for row in tr3_buses}  # 1-based bus indices

    # Assemble structured records
    buses = []
    for bi in range(nbus):
        vr, vi = bus_v_f64[bi]
        vm = math.hypot(vr, vi)
        va_deg = math.degrees(math.atan2(vi, vr)) if (vr != 0.0 or vi != 0.0) else 0.0
        buses.append({
            "index": bi + 1,
            "num": bus_num[bi],
            "name": bus_name[bi],
            "basekv": bus_basekv[bi],
            "ide_sav": bus_ide[bi],
            "ide_raw": abs(bus_ide[bi]),
            "area": bus_area[bi],
            "zone": bus_zone[bi],
            "owner": bus_owner[bi],
            "vm": vm,
            "va_deg": va_deg,
            "vr_f64": vr,
            "vi_f64": vi,
            "vr_f32": bus_v_f32[bi][0],
            "vi_f32": bus_v_f32[bi][1],
            "is_star_bus": (bi + 1) in star_bus_set,
            "rep_bus_idx": bus_rep[bi],
            "rep_bus": bus_num[bus_rep[bi] - 1] if bus_rep[bi] > 0 else 0,
            "jumper_peer_signed": bus_jumper[bi],
            "jumper_peer_bus": bus_num[abs(bus_jumper[bi]) - 1] if bus_jumper[bi] != 0 else 0,
            "num_order": bus_num_order[bi],
            "name_order": bus_name_order[bi],
            "name_rank": bus_name_rank[bi],
            "opt_perm": bus_opt_perm[bi],
            "opt_inv": bus_opt_inv[bi],
            "plant_idx": bus_plant_idx[bi],
            "swsh_idx": bus_swsh_idx[bi],
        })

    # Map loads by traversing bus linked lists so each load carries its bus number
    loads = [None] * nload
    for bi in range(nbus):
        ptr = bus_first_load[bi]
        while ptr:
            li = ptr - 1
            pl, ql, ip, iq, yp, yq = load_pq_ip_yp[li]
            loads[li] = {
                "index": li + 1,
                "bus": bus_num[bi],
                "id": load_id[li],
                "status": load_stat[li],
                "area": load_area[li],
                "zone": load_zone[li],
                "owner": load_owner[li],
                "pl_mw": pl * sbase,
                "ql_mvar": ql * sbase,
                "ip_mw": ip * sbase,
                "iq_mvar": iq * sbase,
                "yp_mw": yp * sbase,
                "yq_mvar": yq * sbase,
                "scale": 0 if load_scale_bytes[li] == ord("N") else 1,
            }
            ptr = load_nxt[li]

    # Map fixed shunts via bus linked lists
    fixed_shunts = [None] * nfxsh
    for bi in range(nbus):
        ptr = bus_first_fxsh[bi]
        while ptr:
            fi = ptr - 1
            g, b = fxsh_gb[fi]
            fixed_shunts[fi] = {
                "index": fi + 1,
                "bus": bus_num[bi],
                "id": fxsh_id[fi],
                "status": fxsh_stat[fi],
                "gl_mw": g * sbase,
                "bl_mvar": b * sbase,
            }
            ptr = fxsh_nxt[fi]

    # Map generators via plants
    plants = []
    generators = [None] * ngen
    bus_by_plant = {bus_plant_idx[bi]: bi for bi in range(nbus) if bus_plant_idx[bi] > 0}
    for pi in range(nplant):
        bi = bus_by_plant[pi + 1]
        ireg_num = bus_num[plant_ireg[pi] - 1] if plant_ireg[pi] > 0 else 0
        plants.append({
            "index": pi + 1,
            "bus": bus_num[bi],
            "pg_mw": plant_pg[pi] * sbase,
            "qg_mvar": plant_qg[pi] * sbase,
            "qmax_mvar": plant_qmax[pi] * sbase,
            "qmin_mvar": plant_qmin[pi] * sbase,
            "vs_pu": plant_vs[pi],
            "ireg": ireg_num,
            "rmpct": plant_rmpct[pi],
        })
        ptr = plant_first_gen[pi]
        while ptr:
            gi = ptr - 1
            generators[gi] = {
                "index": gi + 1,
                "bus": bus_num[bi],
                "id": gen_id[gi],
                "pg_mw": gen_pg[gi] * sbase,
                "qg_mvar": gen_qg[gi] * sbase,
                "qt_mvar": gen_qt[gi] * sbase,
                "qb_mvar": gen_qb[gi] * sbase,
                "vs_pu": plant_vs[pi],
                "ireg": ireg_num,
                "mbase": gen_mbase[gi],
                "zr": gen_zsorce[gi][0],
                "zx": gen_zsorce[gi][1],
                "rt": gen_ztran[gi][0],
                "xt": gen_ztran[gi][1],
                "gtap": gen_gtap[gi],
                "status": gen_stat[gi],
                "rmpct": plant_rmpct[pi],
                "pt_mw": gen_pt[gi] * sbase,
                "pb_mw": gen_pb[gi] * sbase,
                "owner": gen_owner[gi],
                "frac": gen_frac[gi],
                "wmod": gen_wmod[gi],
                "wpf": gen_wpf[gi],
            }
            ptr = gen_nxt[gi]

    # Decode branches (all 771 edges: AC branches + transformer windings)
    branches_all = []
    ac_branches = []
    trf_to_branch: dict[int, dict[str, Any]] = {}
    for idx in range(nbr):
        hb_pos = inv_hb_to_br[idx]
        f_idx = hb_from[hb_pos]
        t_idx = br_to[idx]
        fb = bus_num[f_idx - 1]
        tb = bus_num[t_idx - 1]
        r, x = _c_div_inv(br_y[idx][0], br_y[idx][1])
        gi_sh, bi_sh, gj_sh, bj_sh = br_shunts[idx]
        met_flag = 1 if br_met[idx] == f_idx else (2 if br_met[idx] == t_idx else 1)
        rec = {
            "index": idx + 1,
            "from_bus": fb,
            "to_bus": tb,
            "from_idx": f_idx,
            "to_idx": t_idx,
            "ckt": br_ckt[idx],
            "r_pu": r,
            "x_pu": x,
            "b_pu": br_b_half[idx] * 2.0,
            "ratea_mva": br_ratea[idx],
            "rateb_mva": br_rateb[idx],
            "ratec_mva": br_ratec[idx],
            "gi": gi_sh,
            "bi": bi_sh,
            "gj": gj_sh,
            "bj": bj_sh,
            "status": br_stat[idx],
            "met": met_flag,
            "met_bus": bus_num[br_met[idx] - 1] if br_met[idx] > 0 else 0,
            "len": br_len[idx],
            "owner": br_owner[idx],
            "frac": br_frac[idx],
            "trf_idx_signed": br_trf_idx[idx],
            "jumper_idx": br_jmp_idx[idx],
            "y_real_pu": br_y[idx][0],
            "y_imag_pu": br_y[idx][1],
        }
        branches_all.append(rec)
        if br_trf_idx[idx] == 0:
            ac_branches.append(rec)
        else:
            trf_to_branch[abs(br_trf_idx[idx])] = rec

    # Decode 2-winding and 3-winding transformers
    transformers_2w = []
    tr3_windings: dict[int, list[dict[str, Any]]] = {t + 1: [] for t in range(n3w)}

    for ti in range(ntrf):
        t_idx = ti + 1
        br = trf_to_branch[t_idx]
        rev = br["trf_idx_signed"] < 0
        w1_bus = br["to_bus"] if rev else br["from_bus"]
        w2_bus = br["from_bus"] if rev else br["to_bus"]
        w1_idx = br["to_idx"] if rev else br["from_idx"]
        w2_idx = br["from_idx"] if rev else br["to_idx"]
        mag1 = br["gj"] if rev else br["gi"]
        mag2 = br["bj"] if rev else br["bi"]

        c_raw = xf_cont1[ti]
        if c_raw == 0:
            cont1 = 0
        else:
            c_abs = abs(c_raw)
            c_bus = bus_num[c_abs - 1]
            # In SAV, cont1 < 0 iff controlled bus is on w1 side for normal positive CONT1
            normal_dir = (c_raw < 0) == (c_abs == w1_idx)
            cont1 = c_bus if normal_dir else -c_bus

        r_w, x_w = _c_div_inv(xf_y[ti][0], xf_y[ti][1])
        w_rec = {
            "trf_index": t_idx,
            "branch_index": br["index"],
            "w1_bus": w1_bus,
            "w2_bus": w2_bus,
            "w1_idx": w1_idx,
            "w2_idx": w2_idx,
            "ckt": br["ckt"],
            "name": xf_name[ti],
            "status": br["status"],
            "nmetr": 2 if br["met_bus"] == w1_bus else 1,
            "owner": br["owner"],
            "frac": br["frac"],
            "mag1": mag1,
            "mag2": mag2,
            "r_pu": r_w,
            "x_pu": x_w,
            "sbase_mva": xf_sbase12[ti],
            "windv1_pu_basekv": xf_windv1[ti],
            "windv2_pu_basekv": xf_windv2[ti],
            "nomv1_kv": xf_nomv1[ti],
            "nomv2_kv": xf_nomv2[ti],
            "ang1_deg": math.degrees(xf_ang1_rad[ti]),
            "ratea_mva": br["ratea_mva"],
            "rateb_mva": br["rateb_mva"],
            "ratec_mva": br["ratec_mva"],
            "cod1": xf_cod1[ti],
            "cont1": cont1,
            "rma1": xf_rma1[ti],
            "rmi1": xf_rmi1[ti],
            "vma1": xf_vma1[ti],
            "vmi1": xf_vmi1[ti],
            "ntp1": xf_ntp1[ti],
            "tab1": xf_tab1[ti],
            "cr1": xf_cr1[ti],
            "cx1": xf_cx1[ti],
            "tr3_idx": xf_tr3_idx[ti],
        }
        if xf_tr3_idx[ti] == 0:
            transformers_2w.append(w_rec)
        else:
            tr3_windings[xf_tr3_idx[ti]].append(w_rec)

    transformers_3w = []
    for t in range(n3w):
        b1_i, b2_i, b3_i, bs_i = tr3_buses[t]
        ws = tr3_windings[t + 1]
        # Order windings to match (bus1, bus2, bus3)
        by_w1 = {w["w1_idx"]: w for w in ws}
        w1, w2, w3 = by_w1[b1_i], by_w1[b2_i], by_w1[b3_i]
        star_v = buses[bs_i - 1]
        r12 = w1["r_pu"] + w2["r_pu"]
        x12 = w1["x_pu"] + w2["x_pu"]
        r23 = w2["r_pu"] + w3["r_pu"]
        x23 = w2["x_pu"] + w3["x_pu"]
        r31 = w3["r_pu"] + w1["r_pu"]
        x31 = w3["x_pu"] + w1["x_pu"]
        nm_bus = tr3_nonmet_bus[t]
        nmetr = 1 if nm_bus == b1_i else (2 if nm_bus == b2_i else 3)
        transformers_3w.append({
            "index": t + 1,
            "bus1": bus_num[b1_i - 1],
            "bus2": bus_num[b2_i - 1],
            "bus3": bus_num[b3_i - 1],
            "star_bus": bus_num[bs_i - 1],
            "ckt": tr3_id[t],
            "name": tr3_name[t],
            "stat": tr3_stat[t],
            "nmetr": nmetr,
            "owner": w1["owner"],
            "frac": w1["frac"],
            "mag1": w1["mag1"],
            "mag2": w1["mag2"],
            "r12_pu": r12,
            "x12_pu": x12,
            "sbase12_mva": w1["sbase_mva"],
            "r23_pu": r23,
            "x23_pu": x23,
            "sbase23_mva": w2["sbase_mva"],
            "r31_pu": r31,
            "x31_pu": x31,
            "sbase31_mva": w3["sbase_mva"],
            "vmstar": star_v["vm"],
            "anstar_deg": star_v["va_deg"],
            "windings": [w1, w2, w3],
        })

    # Switched Shunts
    bus_by_swsh = {bus_swsh_idx[bi]: bi for bi in range(nbus) if bus_swsh_idx[bi] > 0}
    switched_shunts = []
    for si in range(nswsh):
        bi = bus_by_swsh[si + 1]
        flags = swsh_flags[si]
        blocks = []
        for k in range(8):
            nk = swsh_n_rows[si][k]
            bk = swsh_b_rows[si][k]
            if nk > 0:
                blocks.append({"steps": nk, "b_mvar": bk * sbase})
        switched_shunts.append({
            "index": si + 1,
            "bus": bus_num[bi],
            "raw_flags": flags,
            "modsw": flags & 0x0F,
            "adjm": 0,
            "stat": 1 if (flags & 0x40) else 0,
            "vswhi": swsh_vswhi[si],
            "vswlo": swsh_vswlo[si],
            "swrem": bus_num[swsh_swrem[si] - 1] if swsh_swrem[si] > 0 else 0,
            "rmpct": swsh_rmpct[si],
            "rmidnt": "            ",
            "binit_mvar": swsh_binit[si] * sbase,
            "blocks": blocks,
        })

    # Jumpers (zero-impedance / merged bus-tie flows stored at end of .sav)
    jumpers = []
    for br in branches_all:
        ji = br["jumper_idx"]
        if ji > 0 and ji <= len(jmp_flows_f32):
            fp_pu, fq_pu = jmp_flows_f32[ji - 1]
            jumpers.append({
                "jumper_index": ji,
                "branch_index": br["index"],
                "from_bus": br["from_bus"],
                "to_bus": br["to_bus"],
                "ckt": br["ckt"],
                "rep_bus": buses[br["from_idx"] - 1]["rep_bus"],
                "p_mw": fp_pu * sbase,
                "q_mvar": fq_pu * sbase,
            })

    solver_options = {
        "blowup_pu": hdr_floats[0],
        "pqbrak_pu": hdr_floats[1],
        "accp": hdr_floats[3],
        "accq": hdr_floats[4],
        "accm": hdr_floats[5],
        "thrshz_pu": hdr_floats[6],
        "accn": hdr_floats[7],
        "toln_pu": hdr_floats[8],
        "toln_mw": hdr_floats[8] * sbase,
        "accty": hdr_floats[9],
        "tolty_pu": hdr_floats[10],
        "tol_gauss_pu": hdr_floats[11],
        "adjthr_pu": hdr_floats[17],
        "acctap": hdr_floats[18],
        "taplim_pu": hdr_floats[19],
        "swvbnd_pu": hdr_floats[20],
        "dvlim_pu": hdr_floats[21],
        "ndvfct": hdr_floats[22],
        "vctolv_pu": hdr_floats[23],
        "vctolq_pu": hdr_floats[24],
        "vctolq_mvar": hdr_floats[24] * sbase,
        "swvbnd_mvar": hdr_floats[25],
        "itmx": hdr_ints[10],
        "itmxn": hdr_ints[11],
        "itmxty": hdr_ints[12],
        "njumpers": len(jumpers),
        "hdr_floats": list(hdr_floats),
        "hdr_ints": list(hdr_ints),
    }

    areas = [
        {
            "id": area_id[i],
            "isw": bus_num[area_isw[i] - 1] if area_isw[i] > 0 else 0,
            "pdes_mw": area_pdes[i] * sbase,
            "ptol_mw": area_ptol[i] * sbase,
            "name": area_name[i],
            "bus_count_nonstar": area_bus_cnt[i],
        }
        for i in range(narea)
    ]
    zones = [{"id": zone_id[i], "name": zone_name[i], "bus_count_nonstar": zone_bus_cnt[i]} for i in range(nzone)]
    owners = [{"id": owner_id[i], "name": owner_name[i], "bus_count_nonstar": owner_bus_cnt[i]} for i in range(nowner)]

    return {
        "metadata": {
            "source_file": str(sav_path),
            "file_size_bytes": len(data),
            "magic": magic,
            "format_tag": format_tag,
            "timestamp": timestamp,
            "sbase_mva": sbase,
            "freqb_hz": freqb,
            "omega_rad_s": hdr_floats[14],
            "thrshz_pu": hdr_floats[6],
            "blowup_pu": hdr_floats[0],
            "pqbrak_pu": hdr_floats[1],
            "title1": title1,
            "title2": title2,
            "counts": counts,
            "solver_options": solver_options,
        },
        "buses": buses,
        "loads": loads,
        "fixed_shunts": fixed_shunts,
        "plants": plants,
        "generators": generators,
        "ac_branches": ac_branches,
        "transformers_2w": transformers_2w,
        "transformers_3w": transformers_3w,
        "areas": areas,
        "zones": zones,
        "owners": owners,
        "switched_shunts": switched_shunts,
        "jumpers": jumpers,
    }


def _i32_bits_to_f32(val: int) -> float:
    return struct.unpack("<f", struct.pack("<i", val))[0]


def _walk_linked_list(heads: tuple[int, ...], nxt: tuple[int, ...], n_items: int) -> list[int]:
    """Return 0-based parent index for each 1-based item slot in a PSS/E linked list."""
    out = [0] * n_items
    for parent_idx, hd in enumerate(heads):
        p = hd
        seen: set[int] = set()
        while 1 <= p <= n_items and p not in seen:
            seen.add(p)
            out[p - 1] = parent_idx
            p = nxt[p - 1]
    return out


def _find_v35_sub_offset(s0: bytes, start: int, nsub: int, nbus: int) -> int:
    """Locate start of substation block deterministically by validating name block + perm array."""
    if nsub <= 0:
        return -1
    name_bytes_len = 40 * nsub
    header_ints_len = 4 * (9 * nsub + 2 * nbus)
    target_perm = list(range(1, nsub + 1))
    end_limit = len(s0) - name_bytes_len - header_ints_len
    for base in range(max(start, 0x0764), end_limit + 1, 4):
        name_slice = s0[base : base + name_bytes_len]
        if not (all(32 <= b <= 126 for b in name_slice) and name_slice[0] != 32):
            continue
        sub_nums = struct.unpack_from(f"<{nsub}i", s0, base + name_bytes_len)
        sub_perm = struct.unpack_from(f"<{nsub}i", s0, base + name_bytes_len + 4 * nsub)
        if all(x > 0 for x in sub_nums) and sorted(sub_perm) == target_perm:
            return base
    return -1


def _find_v35_sysswd_offset(s0: bytes, start: int, nsys: int, nbr: int) -> int:
    """Locate system switching device block when nsub == 0 and nsys > 0."""
    if nsys <= 0 or nbr <= 0:
        return -1
    # Layout after 40*nsys name bytes: type(nsys), stat(nsys), br_to_swd(nbr) containing 1..nsys
    name_bytes_len = 40 * nsys
    span_needed = name_bytes_len + 8 * nsys + 4 * nbr
    for off in range(max(start, 0x0764), len(s0) - span_needed + 1, 4):
        names = s0[off : off + name_bytes_len]
        if not all(32 <= b <= 126 for b in names):
            continue
        types = struct.unpack_from(f"<{nsys}i", s0, off + name_bytes_len)
        stats = struct.unpack_from(f"<{nsys}i", s0, off + name_bytes_len + 4 * nsys)
        if not (all(1 <= t <= 3 for t in types) and all(st in (0, 1) for st in stats)):
            continue
        br_map = struct.unpack_from(f"<{nbr}i", s0, off + name_bytes_len + 8 * nsys)
        nz = [x for x in br_map if x != 0]
        if len(nz) == nsys and sorted(nz) == list(range(1, nsys + 1)):
            return off
    return -1


def _detect_v35_hdr_shift(s0: bytes) -> tuple[int, int]:
    """Detect header alignment shift (0 for LILL28-30 rev<=5, +4 for LILL3020 rev>=6)."""
    subrev = struct.unpack_from("<i", s0, 0x24)[0] if len(s0) >= 0x28 else 0
    order = (4, 0, 8, 12, 16) if subrev >= 6 else (0, 4, 8, 12, 16)
    for sh in order:
        if 0x0764 + sh > len(s0):
            continue
        fl = struct.unpack_from("<28f", s0, 0x3C + sh)
        h4 = struct.unpack_from("<4i", s0, 0xAC + sh)
        blowup, sbase_cand = fl[0], fl[15]
        nbus, nplant, ngen, nbr = h4
        if not (0.5 <= blowup <= 1e4 and 0.1 <= sbase_cand <= 1e6):
            continue
        if not (0 <= nbus <= len(s0) // 16 and nplant >= 0 and ngen >= 0 and nbr >= 0):
            continue
        if nbus > 0 and 0x0764 + sh + 4 <= len(s0):
            b0 = struct.unpack_from("<i", s0, 0x0764 + sh)[0]
            if not (1 <= b0 // 1000 <= 999999):
                continue
        return sh, subrev
    return (4 if subrev >= 6 else 0), subrev


def _decode_lill_v35(
    s0: bytes,
    streams: list[bytes],
    sav_path: Path,
    file_size: int,
    container: str = "PTI_SFL_",
) -> dict[str, Any]:
    """Decode PSS/E v33-v36 (LILL28/LILL29/LILL30/LILL3020) .sav binary stream(s)."""
    format_tag = s0[0x00:0x0D].decode("latin1", errors="replace").strip("\x00 ")
    timestamp = s0[0x0D:0x24].decode("latin1", errors="replace").strip("\x00 ")
    hdr_shift, hdr_subrev = _detect_v35_hdr_shift(s0)
    hdr_floats = struct.unpack_from("<28f", s0, 0x3C + hdr_shift)
    h = struct.unpack_from("<80i", s0, 0xAC + hdr_shift)

    title1 = s0[0x026C + hdr_shift : 0x02A8 + hdr_shift].decode("latin1", errors="replace").rstrip(" \x00")
    title2 = s0[0x02A8 + hdr_shift : 0x02E4 + hdr_shift].decode("latin1", errors="replace").rstrip(" \x00")

    nbus, nplant, ngen, nbr, ntrf, nswsh, n2tdc, nmtdc, njmp = h[0:9]
    ngne = h[9]
    nmsline, nmsdum, niatrans = h[23:26]
    nload, ngenown, nbrown, nfacts, n3w, nvsc = h[26:32]
    nfxsh, narea, nowner, nzone, nind = h[34:39]
    nsys, nsub, nnode, nsswd, nswdt, nterm = h[44:50]
    nimp_tbl = h[67]
    has_seq = h[75]
    max_conv = h[70] or 12
    max_dcbus = h[71] or 20
    max_dcln = h[72] or 20

    sbase = float(hdr_floats[15] or 100.0)
    basfrq = float(hdr_floats[16] or 60.0)
    omega = float(hdr_floats[14] or (2.0 * math.pi * basfrq))

    rev_num = 35
    if format_tag.startswith("LILL"):
        digits = "".join(ch for ch in format_tag[4:6] if ch.isdigit())
        if digits:
            rev_val = int(digits)
            if rev_val >= 31 or hdr_subrev >= 6:
                rev_num = 36
            elif rev_val >= 30:
                rev_num = 35
            else:
                rev_num = 33 if rev_val == 28 else 34

    solver_options = {
        "itmx": h[10],
        "itmxn": h[11],
        "itmxty": h[12],
        "xfrrat": h[16],
        "nxfrat": h[17],
        "mxtpss": h[40],
        "mxswim": h[41],
        "maxisollvls": h[62],
        "camaxreptsln": h[63],
        "chkdupcntlbl": h[64],
        "blowup_pu": float(hdr_floats[0]),
        "pqbrak_pu": float(hdr_floats[1]),
        "accp": float(hdr_floats[3]),
        "accq": float(hdr_floats[4]),
        "accm": float(hdr_floats[5]),
        "tol_gauss_pu": float(hdr_floats[6]),
        "accn": float(hdr_floats[7]),
        "accty": float(hdr_floats[9]),
        "tolty_pu": float(hdr_floats[10]),
        "thrshz_pu": float(hdr_floats[11]),
        "adjthr_pu": float(hdr_floats[17]),
        "acctap": float(hdr_floats[18]),
        "taplim_pu": float(hdr_floats[19]),
        "ndvfct": float(hdr_floats[21]),
        "dvlim_pu": float(hdr_floats[22]),
        "vctolv_pu": float(hdr_floats[23]),
        "vctolq_mvar": float(hdr_floats[24] * sbase),
        "toln_mw": float(hdr_floats[24] * sbase),
        "swvbnd_mvar": float(hdr_floats[25]),
    }

    r = SavReader(s0, 0x0764 + hdr_shift)

    # 1. Buses (part 1)
    bus_ext_raw = r.ints(nbus)
    bus_num = [x // 1000 for x in bus_ext_raw]
    bus_node_code = [x % 1000 for x in bus_ext_raw]
    bus_ide = r.ints(nbus)
    bus_v = r.complex128(nbus)
    bus_nvhi = r.floats(nbus)
    bus_nvlo = r.floats(nbus)
    bus_evhi = r.floats(nbus)
    bus_evlo = r.floats(nbus)
    if h[13] > 0:
        _bus_u1 = r.ints(nbus)
        _bus_u2 = r.ints(nbus)

    # 2. Loads
    if nload > 0:
        bus_first_load = r.ints(nbus)
        load_nxt = r.ints(nload)
        load_pq_6 = r.float_tuples(nload, 6)
        load_stat = r.ints(nload)
        load_area_idx = r.ints(nload)
        load_zone_idx = r.ints(nload)
        load_owner_idx = r.ints(nload)
        load_id = r.chars(nload, 2)
        load_scale_raw = r.uint8s(nload)
        load_intrpt_raw = r.uint8s(nload)
        load_dgen = r.complex64(nload)
        load_dgenm = r.ints(nload)
        _load_hdr = r.ints(1)
        load_bus_idx = _walk_linked_list(bus_first_load, load_nxt, nload)
    else:
        load_bus_idx = []

    # 3. Fixed shunts
    if nfxsh > 0:
        bus_first_fxsh = r.ints(nbus)
        fxsh_nxt = r.ints(nfxsh)
        fxsh_stat = r.ints(nfxsh)
        fxsh_gb = r.complex64(nfxsh)
        fxsh_id = r.chars(nfxsh, 2)
        fxsh_bus_idx = _walk_linked_list(bus_first_fxsh, fxsh_nxt, nfxsh)
    else:
        fxsh_bus_idx = []

    # 4. Buses (part 2)
    bus_name = r.chars(nbus, 12)
    bus_basekv = r.floats(nbus)
    bus_area_idx = r.ints(nbus)
    bus_zone_idx = r.ints(nbus)
    bus_owner_idx = r.ints(nbus)
    _bus_ord = r.int_tuples(nbus, 5) if False else [r.ints(nbus) for _ in range(5)]
    if njmp > 0:
        bus_rep = r.ints(nbus)
        _bus_jmp_peer = r.ints(nbus)
    else:
        bus_rep = ()
    bus_plant_idx = r.ints(nbus)

    # 5. Plants
    plant_pg = r.floats(nplant)
    plant_qg = r.floats(nplant)
    plant_qmax = r.floats(nplant)
    plant_qmin = r.floats(nplant)
    plant_vs = r.floats(nplant)
    plant_ireg = r.ints(nplant)
    plant_nreg = r.ints(nplant)
    plant_rmpct = r.floats(nplant)
    plant_first_gen = r.ints(nplant)
    plant_bus_idx = [-1] * nplant
    for bi, p_i in enumerate(bus_plant_idx):
        if 1 <= p_i <= nplant:
            plant_bus_idx[p_i - 1] = bi

    # 6. Generators
    if ngen > 0:
        gen_nxt = r.ints(ngen)
        gen_stat = r.ints(ngen)
        gen_pg = r.floats(ngen)
        gen_qg = r.floats(ngen)
        gen_qmax = r.floats(ngen)
        gen_qmin = r.floats(ngen)
        gen_mbase = r.floats(ngen)
        gen_zx = r.complex64(ngen)
        gen_rtxt = r.complex64(ngen)
        gen_gtap = r.floats(ngen)
        gen_wmod = r.ints(ngen)
        gen_wpf = r.floats(ngen)
        gen_id = r.chars(ngen, 2)
        gen_pmax = r.floats(ngen)
        gen_pmin = r.floats(ngen)
        gen_first_own = r.ints(ngen)
        own_nxt = r.ints(ngenown)
        own_id = r.ints(ngenown)
        own_frac = r.floats(ngenown)
        _gen_tail = r.ints(ngen)
        gen_bus_idx: list[int] = [0] * ngen
        for pi, hd in enumerate(plant_first_gen):
            p = hd
            seen_g: set[int] = set()
            while 1 <= p <= ngen and p not in seen_g:
                seen_g.add(p)
                gen_bus_idx[p - 1] = max(plant_bus_idx[pi], 0)
                p = gen_nxt[p - 1]

    # 7. Induction machines
    if nind > 0:
        ind_bus_head = r.ints(nbus)
        ind_arrs = [r.ints(nind) for _ in range(35)]
        ind_id = r.chars(nind, 2)
        ind_bus_idx = _walk_linked_list(ind_bus_head, ind_arrs[0], nind)

    # 8. AC branches + Ratings + Branch owners
    if nbr > 0:
        br_h1 = r.ints(nbus)
        br_jbus = r.ints(nbr)
        br_nxt_from = r.ints(nbr)
        br_stat = r.ints(nbr)
        br_ckt = r.chars(nbr, 2)
        _br_h2 = r.ints(nbus)
        _br_j2 = r.ints(nbr)
        _br_n2 = r.ints(nbr)
        _br_ord = r.ints(nbr)
        _br_other_n1 = r.ints(nbr)
        _br_idx2 = r.ints(nbr)
        _br_nxt_to = r.ints(nbr)
        br_y = r.complex64(nbr)
        br_b = r.floats(nbr)
        br_sh = r.float_tuples(nbr, 4)
        br_met = r.ints(nbr)
        br_name = r.chars(nbr, 40)
        _br_seq = r.ints(nbr)

        br_ibus = [b + 1 for b in _walk_linked_list(br_h1, br_nxt_from, nbr)]

        rating_names = r.chars(12, 6)
        rating_descs = r.chars(12, 32)
        rating_mask = r.ints(1)[0]
        rate_cols: dict[int, tuple[float, ...]] = {}
        for bit in range(12):
            if rating_mask & (1 << bit):
                rate_cols[bit] = r.floats(nbr)
        br_len = r.floats(nbr)
        br_first_own = r.ints(nbr)
        brown_nxt = r.ints(nbrown)
        brown_id = r.ints(nbrown)
        brown_frac = r.floats(nbrown)
        br_trf_idx = r.ints(nbr)
    else:
        rating_names, rating_descs, rating_mask, rate_cols = [], [], 0, {}
        br_trf_idx = ()

    # 9. Transformers (2W + inline IMPCOR) + 3W
    impcor_rows: list[dict[str, Any]] = []
    if ntrf > 0:
        xf_pre = [r.ints(ntrf) for _ in range(8)]
        if nimp_tbl > 0:
            tbl_lens = r.ints(nimp_tbl)
            _tbl_flags = r.ints(nimp_tbl)
            for t_idx, tlen in enumerate(tbl_lens, start=1):
                taps = r.floats(tlen)
                factors = r.complex64(tlen)
                for tp, (rf, imf) in zip(taps, factors):
                    impcor_rows.append({"itable": t_idx, "tap": tp, "refact": rf, "imfact": imf})
        xf_y = r.complex64(ntrf)
        xf_ic = r.ints(ntrf)
        xf_cont = r.ints(ntrf)
        xf_node = r.ints(ntrf)
        xf_vma = r.floats(ntrf)
        xf_vmi = r.floats(ntrf)
        xf_rma = r.floats(ntrf)
        xf_rmi = r.floats(ntrf)
        _xf_u0 = r.ints(ntrf)
        xf_ntp = r.ints(ntrf)
        xf_crcx = r.complex64(ntrf)
        xf_tab = r.ints(ntrf)

    if n3w > 0:
        trf_to_3w = r.ints(ntrf)
        w3_buses = r.int_tuples(n3w, 4)  # (w1_bus_idx, w2_bus_idx, w3_bus_idx, star_bus_idx)
        w3_ord = r.ints(n3w)
        _w3_u1 = r.ints(n3w)
        w3_id = r.chars(n3w, 2)
        w3_name = r.chars(n3w, 40)
        w3_tail = r.ints(n3w)
    else:
        trf_to_3w = (0,) * ntrf
        w3_buses = []

    # 10. FACTS
    facts_raw: list[dict[str, Any]] = []
    if nfacts > 0:
        f_arrs = [r.ints(nfacts) for _ in range(28)]
        f_names = r.chars(nfacts, 12)
        f_mnames = r.chars(nfacts, 12)
        for i in range(nfacts):
            mode = f_arrs[0][i] & 0xF
            ib_idx = f_arrs[2][i]
            jb_idx = f_arrs[3][i]
            fc_idx = f_arrs[5][i]
            linx_inv = _i32_bits_to_f32(f_arrs[26][i])
            facts_raw.append({
                "name": f_names[i],
                "ibus": bus_num[ib_idx - 1] if 1 <= ib_idx <= nbus else 0,
                "jbus": bus_num[jb_idx - 1] if 1 <= jb_idx <= nbus else 0,
                "mode": mode,
                "pdes": _i32_bits_to_f32(f_arrs[17][i]) * sbase,
                "qdes": _i32_bits_to_f32(f_arrs[18][i]) * sbase,
                "vset": _i32_bits_to_f32(f_arrs[19][i]),
                "vtmx": _i32_bits_to_f32(f_arrs[20][i]),
                "vtmn": _i32_bits_to_f32(f_arrs[21][i]),
                "trmx": _i32_bits_to_f32(f_arrs[22][i]) * sbase,
                "shmx": _i32_bits_to_f32(f_arrs[23][i]) * sbase,
                "vsmx": _i32_bits_to_f32(f_arrs[24][i]),
                "imx": _i32_bits_to_f32(f_arrs[25][i]),
                "linx": (-1.0 / linx_inv) if abs(linx_inv) > 1e-12 else 0.0,
                "rmpct": _i32_bits_to_f32(f_arrs[27][i]),
                "owner_idx": f_arrs[4][i],
                "set1": _i32_bits_to_f32(f_arrs[14][i]) * sbase,
                "set2": _i32_bits_to_f32(f_arrs[15][i]) * sbase,
                "vsref": (f_arrs[0][i] >> 4) & 3,
                "fcreg": bus_num[fc_idx - 1] if 1 <= fc_idx <= nbus else 0,
                "nreg": 0,
                "mname": f_mnames[i],
            })

    # 11. 2-Terminal DC
    twotermdc_raw: list[dict[str, Any]] = []
    if n2tdc > 0:
        t_arrs = [r.ints(n2tdc) for _ in range(55)]
        t_idr = r.chars(n2tdc, 2)
        t_idi = r.chars(n2tdc, 2)
        t_names = r.chars(n2tdc, 12)
        for i in range(n2tdc):
            ipr_idx, ipi_idx = t_arrs[0][i], t_arrs[1][i]
            icr_idx, ici_idx = t_arrs[9][i], t_arrs[10][i]
            ifr_idx, itr_idx = t_arrs[7][i], t_arrs[8][i]
            ifi_idx, iti_idx = t_arrs[12][i], t_arrs[13][i]
            met_char = "R" if t_arrs[4][i] == 1 else "I"
            twotermdc_raw.append({
                "name": t_names[i],
                "mdc": t_arrs[2][i],
                "rdc": _i32_bits_to_f32(t_arrs[28][i]),
                "setvl": _i32_bits_to_f32(t_arrs[27][i]),
                "vschd": _i32_bits_to_f32(t_arrs[30][i]),
                "vcmod": _i32_bits_to_f32(t_arrs[31][i]),
                "rcomp": _i32_bits_to_f32(t_arrs[29][i]),
                "delti": _i32_bits_to_f32(t_arrs[32][i]),
                "met": met_char,
                "dcvmin": _i32_bits_to_f32(t_arrs[51][i]),
                "cccitmx": t_arrs[14][i],
                "cccacc": _i32_bits_to_f32(t_arrs[54][i]),
                "ipr": bus_num[ipr_idx - 1] if 1 <= ipr_idx <= nbus else 0,
                "nbr": t_arrs[3][i],
                "anmxr": _i32_bits_to_f32(t_arrs[34][i]),
                "anmnr": _i32_bits_to_f32(t_arrs[33][i]),
                "rcr": _i32_bits_to_f32(t_arrs[49][i]),
                "xcr": _i32_bits_to_f32(t_arrs[37][i]),
                "ebasr": _i32_bits_to_f32(t_arrs[39][i]),
                "trr": _i32_bits_to_f32(t_arrs[41][i]),
                "tapr": _i32_bits_to_f32(t_arrs[22][i]),
                "tmxr": _i32_bits_to_f32(t_arrs[43][i]),
                "tmnr": _i32_bits_to_f32(t_arrs[44][i]),
                "stpr": _i32_bits_to_f32(t_arrs[45][i]),
                "icr": bus_num[icr_idx - 1] if 1 <= icr_idx <= nbus else 0,
                "ndr": 0,
                "ifr": bus_num[ifr_idx - 1] if 1 <= ifr_idx <= nbus else 0,
                "itr": bus_num[itr_idx - 1] if 1 <= itr_idx <= nbus else 0,
                "idr": t_idr[i],
                "xcapr": _i32_bits_to_f32(t_arrs[52][i]),
                "ipi": bus_num[ipi_idx - 1] if 1 <= ipi_idx <= nbus else 0,
                "nbi": t_arrs[4][i],
                "anmxi": _i32_bits_to_f32(t_arrs[36][i]),
                "anmni": _i32_bits_to_f32(t_arrs[35][i]),
                "rci": _i32_bits_to_f32(t_arrs[50][i]),
                "xci": _i32_bits_to_f32(t_arrs[38][i]),
                "ebasi": _i32_bits_to_f32(t_arrs[40][i]),
                "tri": _i32_bits_to_f32(t_arrs[42][i]),
                "tapi": _i32_bits_to_f32(t_arrs[23][i]),
                "tmxi": _i32_bits_to_f32(t_arrs[46][i]),
                "tmni": _i32_bits_to_f32(t_arrs[47][i]),
                "stpi": _i32_bits_to_f32(t_arrs[48][i]),
                "ici": bus_num[ici_idx - 1] if 1 <= ici_idx <= nbus else 0,
                "ndi": 0,
                "ifi": bus_num[ifi_idx - 1] if 1 <= ifi_idx <= nbus else 0,
                "iti": bus_num[iti_idx - 1] if 1 <= iti_idx <= nbus else 0,
                "idi": t_idi[i],
                "xcapi": _i32_bits_to_f32(t_arrs[53][i]),
            })

    # 12. VSC DC
    vscdc_raw: list[dict[str, Any]] = []
    if nvsc > 0:
        v_pre = [r.ints(nvsc) for _ in range(12)]
        v_names = r.chars(nvsc, 12)
        vp = [r.int_tuples(nvsc, 2) for _ in range(20)]
        for i in range(nvsc):
            b1_idx, b2_idx = vp[0][i]
            vr1_idx, vr2_idx = vp[3][i]
            vscdc_raw.append({
                "name": v_names[i],
                "mdc": v_pre[0][i],
                "rdc": _i32_bits_to_f32(v_pre[7][i]),
                "o1_idx": v_pre[1][i], "f1": _i32_bits_to_f32(v_pre[8][i]),
                "o2_idx": v_pre[2][i], "f2": _i32_bits_to_f32(v_pre[9][i]),
                "o3_idx": v_pre[3][i], "f3": _i32_bits_to_f32(v_pre[10][i]),
                "o4_idx": v_pre[4][i], "f4": _i32_bits_to_f32(v_pre[11][i]),
                "ibus1": bus_num[b1_idx - 1] if 1 <= b1_idx <= nbus else 0,
                "type1": vp[1][i][0], "mode1": vp[2][i][0],
                "dcset1": _i32_bits_to_f32(vp[7][i][0]), "acset1": _i32_bits_to_f32(vp[8][i][0]),
                "aloss1": _i32_bits_to_f32(vp[9][i][0]), "bloss1": _i32_bits_to_f32(vp[10][i][0]),
                "minloss1": _i32_bits_to_f32(vp[11][i][0]), "smax1": _i32_bits_to_f32(vp[12][i][0]),
                "imax1": _i32_bits_to_f32(vp[13][i][0]), "pwf1": _i32_bits_to_f32(vp[14][i][0]),
                "maxq1": _i32_bits_to_f32(vp[15][i][0]) * sbase, "minq1": _i32_bits_to_f32(vp[16][i][0]) * sbase,
                "vsreg1": bus_num[vr1_idx - 1] if 1 <= vr1_idx <= nbus else 0,
                "nreg1": vp[4][i][0], "rmpct1": _i32_bits_to_f32(vp[17][i][0]),
                "ibus2": bus_num[b2_idx - 1] if 1 <= b2_idx <= nbus else 0,
                "type2": vp[1][i][1], "mode2": vp[2][i][1],
                "dcset2": _i32_bits_to_f32(vp[7][i][1]), "acset2": _i32_bits_to_f32(vp[8][i][1]),
                "aloss2": _i32_bits_to_f32(vp[9][i][1]), "bloss2": _i32_bits_to_f32(vp[10][i][1]),
                "minloss2": _i32_bits_to_f32(vp[11][i][1]), "smax2": _i32_bits_to_f32(vp[12][i][1]),
                "imax2": _i32_bits_to_f32(vp[13][i][1]), "pwf2": _i32_bits_to_f32(vp[14][i][1]),
                "maxq2": _i32_bits_to_f32(vp[15][i][1]) * sbase, "minq2": _i32_bits_to_f32(vp[16][i][1]) * sbase,
                "vsreg2": bus_num[vr2_idx - 1] if 1 <= vr2_idx <= nbus else 0,
                "nreg2": vp[4][i][1], "rmpct2": _i32_bits_to_f32(vp[17][i][1]),
                "p1_mw": _i32_bits_to_f32(vp[5][i][0]) * sbase,
                "q1_mvar": _i32_bits_to_f32(vp[6][i][0]) * sbase,
                "p2_mw": _i32_bits_to_f32(vp[5][i][1]) * sbase,
                "q2_mvar": _i32_bits_to_f32(vp[6][i][1]) * sbase,
            })

    # 13. Multi-Terminal DC
    ntermdc_rows: list[list[Any]] = []
    ntermdcconv_rows: list[list[Any]] = []
    ntermdcbus_rows: list[list[Any]] = []
    ntermdclink_rows: list[list[Any]] = []
    if nmtdc > 0:
        for _ in range(nmtdc):
            mt_hdr = r.ints(8)
            mt_name = r.chars(1, 12)[0].strip()
            nconv, ndcbs, ndcln, vconv_idx, _, _, mdc, vcmod_i = mt_hdr
            conv_arrs = [r.ints(max_conv) for _ in range(22)]
            dcb_v = r.floats(max_dcbus)
            dcb_ints = [r.ints(max_dcbus) for _ in range(4)]
            dcb_names = r.chars(max_dcbus, 12)
            dcl_r = r.floats(max_dcln)
            dcl_l = r.floats(max_dcln)
            dcl_i = r.ints(max_dcln)
            dcl_j = r.ints(max_dcln)
            dcl_met = r.ints(max_dcln)
            dcl_ckt = r.chars(max_dcln, 1)

            vconv_bus_i = conv_arrs[17][vconv_idx - 1] if 1 <= vconv_idx <= nconv else vconv_idx
            vconv_bus = bus_num[vconv_bus_i - 1] if 1 <= vconv_bus_i <= nbus else 0
            ntermdc_rows.append([mt_name, nconv, ndcbs, ndcln, mdc, vconv_bus, _i32_bits_to_f32(vcmod_i), 0])
            for ci in range(nconv):
                ib_i = conv_arrs[17][ci]
                ntermdcconv_rows.append([
                    mt_name,
                    bus_num[ib_i - 1] if 1 <= ib_i <= nbus else 0,
                    conv_arrs[21][ci],
                    _i32_bits_to_f32(conv_arrs[7][ci]),
                    _i32_bits_to_f32(conv_arrs[6][ci]),
                    _i32_bits_to_f32(conv_arrs[12][ci]),
                    _i32_bits_to_f32(conv_arrs[11][ci]),
                    _i32_bits_to_f32(conv_arrs[14][ci]),
                    _i32_bits_to_f32(conv_arrs[13][ci]),
                    _i32_bits_to_f32(conv_arrs[16][ci]),
                    _i32_bits_to_f32(conv_arrs[8][ci]),
                    _i32_bits_to_f32(conv_arrs[9][ci]),
                    _i32_bits_to_f32(conv_arrs[10][ci]),
                    _i32_bits_to_f32(conv_arrs[5][ci]),
                    _i32_bits_to_f32(conv_arrs[15][ci]),
                    _i32_bits_to_f32(conv_arrs[15][ci]),
                    conv_arrs[20][ci],
                ])
            for bi in range(ndcbs):
                cb_idx = dcb_ints[3][bi]
                ntermdcbus_rows.append([
                    mt_name,
                    bi + 1,
                    bus_num[cb_idx - 1] if 1 <= cb_idx <= nbus else 0,
                    dcb_ints[1][bi],
                    dcb_ints[2][bi],
                    dcb_names[bi].strip(),
                    dcb_ints[0][bi],
                    0.0,
                    1,
                ])
            for li in range(ndcln):
                ntermdclink_rows.append([
                    mt_name,
                    dcl_i[li],
                    dcl_j[li],
                    dcl_ckt[li].strip() or "1",
                    dcl_met[li],
                    dcl_r[li],
                    dcl_l[li],
                ])

    # 14. Switched shunts
    switched_shunts: list[dict[str, Any]] = []
    if nswsh > 0:
        swsh_bus_head = r.ints(nbus)
        swsh_nxt = r.ints(nswsh)
        swsh_id = r.chars(nswsh, 2)
        swsh_u32 = r.ints(nswsh)
        swsh_binit = r.floats(nswsh)
        swsh_vswhi = r.floats(nswsh)
        swsh_vswlo = r.floats(nswsh)
        swsh_swreg = r.ints(nswsh)
        swsh_nreg = r.ints(nswsh)
        swsh_rmpct = r.floats(nswsh)
        _swsh_rmidnt_i = r.ints(nswsh)
        swsh_n_blocks = r.int_tuples(nswsh, 8)
        swsh_b_blocks = r.float_tuples(nswsh, 8)
        if has_seq > 0:
            _swsh_seq = r.floats(9 * nswsh)
        swsh_bus_idx = _walk_linked_list(swsh_bus_head, swsh_nxt, nswsh)
        for i in range(nswsh):
            u = swsh_u32[i]
            modsw = u & 0x7
            adjm = (u >> 3) & 0x7
            stat = (u >> 6) & 0x1
            reg_idx = swsh_swreg[i]
            blocks: list[dict[str, Any]] = []
            for k in range(8):
                steps = swsh_n_blocks[i][k]
                b_mvar = swsh_b_blocks[i][k] * sbase
                if steps > 0 or abs(b_mvar) > 1e-9:
                    blocks.append({"steps": steps, "b_mvar": b_mvar})
            switched_shunts.append({
                "index": i + 1,
                "bus": bus_num[swsh_bus_idx[i]],
                "id": swsh_id[i],
                "raw_flags": u,
                "modsw": modsw,
                "adjm": adjm,
                "stat": stat,
                "vswhi": swsh_vswhi[i],
                "vswlo": swsh_vswlo[i],
                "swrem": bus_num[reg_idx - 1] if 1 <= reg_idx <= nbus else 0,
                "nreg": swsh_nreg[i],
                "rmpct": swsh_rmpct[i],
                "rmidnt": vscdc_raw[_swsh_rmidnt_i[i] - 1]["name"].strip() if 1 <= _swsh_rmidnt_i[i] <= len(vscdc_raw) else "",
                "binit_mvar": swsh_binit[i] * sbase,
                "blocks": blocks,
            })

    # 15. Area / Owner / Zone + AZO
    area_perm = r.ints(narea)
    area_num = r.ints(narea)
    own_perm = r.ints(nowner)
    own_num = r.ints(nowner)
    zone_perm = r.ints(nzone)
    zone_num = r.ints(nzone)
    area_isw_idx = r.ints(narea)
    area_pdes = r.floats(narea)
    area_ptol = r.floats(narea)
    area_names = r.chars(narea, 12)
    zone_names = r.chars(nzone, 12)
    owner_names = r.chars(nowner, 12)
    azo_area = r.ints(narea)
    azo_zone = r.ints(nzone)
    azo_owner = r.ints(nowner)

    # 16. Jumper post block
    jumpers: list[dict[str, Any]] = []
    if njmp > 0:
        br_to_jmp = r.ints(nbr)
        jmp_pq = r.complex64(njmp)
    else:
        br_to_jmp = (0,) * nbr
        jmp_pq = []

    # 17. Multi-section lines
    msline_rows: list[list[Any]] = []
    if nmsline > 0:
        _ms_bus = r.ints(nbus)
        _ms_br = r.ints(nbr)
        ms_ibus = r.ints(nmsline)
        ms_jbus = r.ints(nmsline)
        ms_seg_idx = r.ints(nmsdum)
        ms_dum_i = r.ints(nmsdum)
        ms_dum_j = r.ints(nmsdum)
        ms_id = r.chars(nmsline, 1)
        ms_ckt = r.chars(nmsdum, 2)
        ms_met_bus = r.ints(nmsline)
        # Reconstruct dummy buses per msline from endpoints (ibus, jbus)
        for i in range(nmsline):
            ib_i, jb_i = ms_ibus[i], ms_jbus[i]
            met = 1 if ms_met_bus[i] == ib_i else 2
            mslid = f"&{ms_id[i].strip()}" if ms_id[i].strip() else "&1"
            dums: list[int] = []
            for di in range(nmsdum):
                # Dummy segments belonging to this msline have internal dummy buses adjacent to ib_i..jb_i
                b_d = ms_dum_i[di]
                if 1 <= b_d <= nbus and b_d not in (ib_i, jb_i) and bus_num[b_d - 1] not in dums:
                    # Associate via proximity in segment chain or endpoint match
                    if ms_dum_j[di] == jb_i or di // max(nmsdum // nmsline, 1) == i:
                        dums.append(bus_num[b_d - 1])
            row_dums = (dums + [None] * 9)[:9]
            msline_rows.append([
                bus_num[ib_i - 1] if 1 <= ib_i <= nbus else 0,
                bus_num[jb_i - 1] if 1 <= jb_i <= nbus else 0,
                mslid,
                met,
                *row_dums,
            ])

    # 18. Inter-area transfers
    iatrans_rows: list[list[Any]] = []
    if niatrans > 0:
        ia_from = r.ints(niatrans)
        ia_to = r.ints(niatrans)
        ia_ptran = r.floats(niatrans)
        ia_trid = r.chars(niatrans, 1)
        for i in range(niatrans):
            iatrans_rows.append([ia_from[i], ia_to[i], ia_trid[i].strip() or "1", ia_ptran[i]])

    # 19. Post-iatrans nbus+nbr link block
    if r.pos + 4 * (nbus + nbr) <= len(s0):
        _tail_bn = r.ints(nbus + nbr)

    # 20. Locate optional Substation + System Switching Device blocks (needed before branch classification)
    star_bus_indices = {wb[3] for wb in w3_buses if 1 <= wb[3] <= nbus}
    sub_rows: list[list[Any]] = []
    subnode_rows: list[list[Any]] = []
    subswd_rows: list[list[Any]] = []
    subterm_rows: list[list[Any]] = []
    sysswd_rows: list[list[Any]] = []
    br_to_swd = [0] * nbr
    sys_meta: dict[int, tuple[str, int, int]] = {}

    p_sub = _find_v35_sub_offset(s0, r.pos, nsub, nbus)
    if p_sub >= 0:
        sr = SavReader(s0, p_sub)
        sub_names = sr.chars(nsub, 40)
        sub_num = sr.ints(nsub)
        sub_perm = sr.ints(nsub)
        _sub_nnode_cnt = sr.ints(nsub)
        sub_long = sr.floats(nsub)
        sub_lati = sr.floats(nsub)
        sub_srg = sr.floats(nsub)
        _sub_tail = sr.ints(3 * nsub + 2 * nbus)
        for p in sub_perm:
            idx = p - 1
            if 0 <= idx < nsub:
                sub_rows.append([sub_num[idx], sub_names[idx], sub_lati[idx], sub_long[idx], sub_srg[idx]])

        sub_idx_by_slot = {i + 1: sub_num[i] for i in range(nsub)}
        subnode_names = sr.chars(nnode, 40)
        _sn_inode = sr.ints(nnode)
        sn_sub_idx = sr.ints(nnode)
        sn_stat = sr.ints(nnode)
        sn_bus_idx = sr.ints(nnode)
        _sn_rem = sr.ints(2 * nnode + nbus)
        gnode_to_sub_local: dict[int, tuple[int, int]] = {}
        local_ctr: dict[int, int] = {}
        for ni in range(nnode):
            isub = sub_idx_by_slot.get(sn_sub_idx[ni], sn_sub_idx[ni])
            loc = local_ctr.get(isub, 0) + 1
            local_ctr[isub] = loc
            gnode_to_sub_local[ni + 1] = (isub, loc)
            bi = sn_bus_idx[ni]
            subnode_rows.append([
                isub,
                loc,
                subnode_names[ni],
                bus_num[bi - 1] if 1 <= bi <= nbus else 0,
                sn_stat[ni],
                None,
                None,
            ])

        swdid_sig = s0.find(b"1 1 1 1 ", sr.pos)
        if swdid_sig >= 0:
            p_swd_names = swdid_sig - 4 * nbr - 8 * nswdt - 40 * nswdt
            if p_swd_names >= sr.pos and p_swd_names + 40 * nswdt + 16 * 4 * nswdt + 2 * 4 * nnode + 4 * nbr + _align4(2 * nswdt) <= len(s0):
                swr = SavReader(s0, p_swd_names)
                swd_names = swr.chars(nswdt, 40)
                swd_type = swr.ints(nswdt)
                swd_stat = swr.ints(nswdt)
                br_to_swd = list(swr.ints(nbr))
                swd_id = swr.chars(nswdt, 2)
                swd_nstat = swr.ints(nswdt)
                _swd_idx = swr.ints(nswdt)
                swd_rate1 = swr.floats(nswdt)
                swd_rate2 = swr.floats(nswdt)
                swd_rate3 = swr.floats(nswdt)
                swd_xpu = swr.floats(nswdt)
                _swd_mid = swr.ints(4 * nswdt + 2 * nnode)
                swd_jnode = swr.ints(nswdt)
                swd_inode = swr.ints(nswdt)
                for si in range(nswdt):
                    gi, gj = swd_inode[si], swd_jnode[si]
                    if gi <= 0 or gj <= 0:
                        continue
                    isub, loc_i = gnode_to_sub_local.get(gi, (0, 0))
                    _, loc_j = gnode_to_sub_local.get(gj, (0, 0))
                    subswd_rows.append([
                        isub, loc_i, loc_j, swd_id[si], swd_names[si],
                        swd_type[si], swd_stat[si], swd_nstat[si],
                        swd_xpu[si], swd_rate1[si], swd_rate2[si], swd_rate3[si],
                    ])
    elif nsys > 0:
        p_sys = _find_v35_sysswd_offset(s0, r.pos, nsys, nbr)
        if p_sys >= 0:
            ssr = SavReader(s0, p_sys)
            sys_names = ssr.chars(nsys, 40)
            sys_types = ssr.ints(nsys)
            sys_stats = ssr.ints(nsys)
            br_to_swd = list(ssr.ints(nbr))
            sys_meta = {i + 1: (sys_names[i], sys_types[i], sys_stats[i]) for i in range(nsys)}

    # Build normalized area/zone/owner maps & bus lists
    areas_by_slot = {i + 1: area_num[i] for i in range(narea)}
    zones_by_slot = {i + 1: zone_num[i] for i in range(nzone)}
    owners_by_slot = {i + 1: own_num[i] for i in range(nowner)}
    for fr in facts_raw:
        oi = fr.pop("owner_idx", 1)
        fr["owner"] = owners_by_slot.get(oi, oi or 1)
    for vr in vscdc_raw:
        for k_ow in range(1, 5):
            oi = vr.pop(f"o{k_ow}_idx", 0)
            vr[f"o{k_ow}"] = owners_by_slot.get(oi, oi)

    bus_cnt_area: dict[int, int] = {}
    bus_cnt_zone: dict[int, int] = {}
    bus_cnt_owner: dict[int, int] = {}
    buses: list[dict[str, Any]] = []
    for i in range(nbus):
        is_star = (i + 1) in star_bus_indices or (bus_num[i] > 999999 and bus_name[i].startswith("~~~~~~"))
        vr, vi = bus_v[i]
        vm = math.hypot(vr, vi)
        va_rad = math.atan2(vi, vr)
        va_deg = math.degrees(va_rad)
        ide_sav = bus_ide[i]
        ide_raw = 3 if ide_sav == 3 else (2 if abs(ide_sav) == 2 else abs(ide_sav))
        ar_id = areas_by_slot.get(bus_area_idx[i], bus_area_idx[i] or 1)
        zn_id = zones_by_slot.get(bus_zone_idx[i], bus_zone_idx[i] or 1)
        ow_id = owners_by_slot.get(bus_owner_idx[i], bus_owner_idx[i] or 1)
        if not is_star:
            bus_cnt_area[ar_id] = bus_cnt_area.get(ar_id, 0) + 1
            bus_cnt_zone[zn_id] = bus_cnt_zone.get(zn_id, 0) + 1
            bus_cnt_owner[ow_id] = bus_cnt_owner.get(ow_id, 0) + 1
        buses.append({
            "index": i + 1,
            "num": bus_num[i],
            "node_code": bus_node_code[i],
            "basekv": bus_basekv[i],
            "name": bus_name[i],
            "vr_f64": vr,
            "vi_f64": vi,
            "vr_f32": vr,
            "vi_f32": vi,
            "vm": vm,
            "va_rad": va_rad,
            "va_deg": va_deg,
            "ide_sav": ide_sav,
            "ide_raw": ide_raw,
            "is_star_bus": is_star,
            "area": ar_id,
            "zone": zn_id,
            "owner": ow_id,
            "nvhi_pu": bus_nvhi[i],
            "nvlo_pu": bus_nvlo[i],
            "evhi_pu": bus_evhi[i],
            "evlo_pu": bus_evlo[i],
            "plant_idx": bus_plant_idx[i],
            "swsh_idx": 0,
            "rep_bus_idx": bus_rep[i] if bus_rep and i < len(bus_rep) else 0,
            "rep_bus": bus_num[bus_rep[i] - 1] if (bus_rep and i < len(bus_rep) and 1 <= bus_rep[i] <= nbus) else 0,
            "jumper_peer_signed": 0,
            "jumper_peer_bus": 0,
            "opt_perm": _bus_ord[0][i],
            "opt_inv": _bus_ord[1][i],
            "num_order": _bus_ord[2][i],
            "name_order": _bus_ord[3][i],
            "name_rank": _bus_ord[4][i],
        })

    loads: list[dict[str, Any]] = []
    for i in range(nload):
        pl, ql, ip, iq, yp, yq = load_pq_6[i]
        dg_p, dg_q = load_dgen[i]
        ar_id = areas_by_slot.get(load_area_idx[i], load_area_idx[i] or 1)
        zn_id = zones_by_slot.get(load_zone_idx[i], load_zone_idx[i] or 1)
        ow_id = owners_by_slot.get(load_owner_idx[i], load_owner_idx[i] or 1)
        sc_byte = load_scale_raw[i]
        in_byte = load_intrpt_raw[i]
        loads.append({
            "index": i + 1,
            "bus": bus_num[load_bus_idx[i]] if nbus > 0 else 0,
            "id": load_id[i],
            "status": load_stat[i],
            "area": ar_id,
            "zone": zn_id,
            "owner": ow_id,
            "pl_mw": pl * sbase,
            "ql_mvar": ql * sbase,
            "ip_mw": ip * sbase,
            "iq_mvar": iq * sbase,
            "yp_mw": yp * sbase,
            "yq_mvar": yq * sbase,
            "intrpt": 1 if in_byte in (1, 89) else 0,
            "scale": 0 if sc_byte in (0, 78) else 1,
            "dgen_mw": dg_p * sbase,
            "dgen_mvar": dg_q * sbase,
            "dgenm": load_dgenm[i],
        })

    fixed_shunts: list[dict[str, Any]] = []
    for i in range(nfxsh):
        g_pu, b_pu = fxsh_gb[i]
        fixed_shunts.append({
            "index": i + 1,
            "bus": bus_num[fxsh_bus_idx[i]] if nbus > 0 else 0,
            "id": fxsh_id[i],
            "status": fxsh_stat[i],
            "gl_mw": g_pu * sbase,
            "bl_mvar": b_pu * sbase,
        })

    plants: list[dict[str, Any]] = []
    for i in range(nplant):
        b_i = plant_bus_idx[i]
        if not (0 <= b_i < nbus):
            continue
        reg_i = plant_ireg[i]
        plants.append({
            "index": i + 1,
            "bus": bus_num[b_i],
            "pg_mw": plant_pg[i] * sbase,
            "qg_mvar": plant_qg[i] * sbase,
            "qmax_mvar": plant_qmax[i] * sbase,
            "qmin_mvar": plant_qmin[i] * sbase,
            "vs_pu": plant_vs[i],
            "ireg": bus_num[reg_i - 1] if 1 <= reg_i <= nbus else 0,
            "nreg": plant_nreg[i],
            "rmpct": plant_rmpct[i],
        })
    plant_map = {p["bus"]: p for p in plants}

    generators: list[dict[str, Any]] = []
    for i in range(ngen):
        gb = bus_num[gen_bus_idx[i]]
        pl = plant_map.get(gb, {"vs_pu": 1.0, "ireg": 0, "nreg": 0, "rmpct": 100.0})
        pg_pu, qg_pu = gen_pg[i], gen_qg[i]
        zr, zx = gen_zx[i]
        rt, xt = gen_rtxt[i]
        gtap = gen_gtap[i]
        ow_pairs: list[tuple[int, float]] = []
        op = gen_first_own[i]
        seen_o: set[int] = set()
        while 1 <= op <= ngenown and op not in seen_o and len(ow_pairs) < 4:
            seen_o.add(op)
            ow_pairs.append((owners_by_slot.get(own_id[op - 1], own_id[op - 1]), own_frac[op - 1]))
            op = own_nxt[op - 1]
        if not ow_pairs:
            ow_pairs = [(1, 1.0)]
        generators.append({
            "index": i + 1,
            "bus": gb,
            "id": gen_id[i],
            "status": gen_stat[i],
            "pg_mw": pg_pu * sbase,
            "qg_mvar": qg_pu * sbase,
            "qt_mvar": gen_qmax[i] * sbase,
            "qb_mvar": gen_qmin[i] * sbase,
            "pt_mw": gen_pmax[i] * sbase,
            "pb_mw": gen_pmin[i] * sbase,
            "qmax_mvar": gen_qmax[i] * sbase,
            "qmin_mvar": gen_qmin[i] * sbase,
            "vs_pu": pl["vs_pu"],
            "ireg": pl["ireg"],
            "nreg": pl["nreg"],
            "mbase": gen_mbase[i],
            "mbase_mva": gen_mbase[i],
            "zr": zr,
            "zx": zx,
            "rt": rt,
            "xt": xt,
            "zr_pu": zr,
            "zx_pu": zx,
            "rt_pu": rt,
            "xt_pu": xt,
            "gtap": gtap if gtap != 0.0 else 1.0,
            "rmpct": pl["rmpct"],
            "wmod": gen_wmod[i],
            "wpf": gen_wpf[i],
            "owner": ow_pairs[0][0],
            "frac": ow_pairs[0][1],
            "owners": ow_pairs,
        })

    indmach_rows: list[list[Any]] = []
    for i in range(nind):
        u = ind_arrs[1][i]
        st = u & 0x7
        sc = (u >> 3) & 0x3
        pcode = (u >> 5) & 0x3
        dc = (u >> 9) & 0x3
        bc = (u >> 13) & 0x3
        tc = 1
        fl = [_i32_bits_to_f32(ind_arrs[k][i]) for k in range(35)]
        indmach_rows.append([
            bus_num[ind_bus_idx[i]] if nbus > 0 else 0,
            ind_id[i].strip() or "1",
            st,
            sc,
            dc,
            areas_by_slot.get(ind_arrs[2][i], ind_arrs[2][i]),
            zones_by_slot.get(ind_arrs[3][i], ind_arrs[3][i]),
            owners_by_slot.get(ind_arrs[4][i], ind_arrs[4][i]),
            "",
            tc,
            bc,
            fl[5],
            fl[6],
            pcode,
            fl[7],
            fl[22], fl[23], fl[24], fl[25], fl[26],
            fl[8], fl[9], fl[10], fl[11], fl[12], fl[13], fl[14], fl[15],
            fl[16], fl[17], fl[18], fl[19], fl[20], fl[21], fl[27],
        ])

    # AC branches & Transformers
    ac_branches: list[dict[str, Any]] = []
    trf_host_br: dict[int, tuple[int, bool]] = {}
    for i in range(nbr):
        ib_i = br_ibus[i]
        jb_i = br_jbus[i]
        from_b = bus_num[ib_i - 1] if 1 <= ib_i <= nbus else 0
        to_b = bus_num[jb_i - 1] if 1 <= jb_i <= nbus else 0
        rates12 = [rate_cols[bit][i] if bit in rate_cols else 0.0 for bit in range(12)]
        ow_pairs = []
        op = br_first_own[i]
        seen_o = set()
        while 1 <= op <= nbrown and op not in seen_o and len(ow_pairs) < 4:
            seen_o.add(op)
            ow_pairs.append((owners_by_slot.get(brown_id[op - 1], brown_id[op - 1]), brown_frac[op - 1]))
            op = brown_nxt[op - 1]
        if not ow_pairs:
            ow_pairs = [(1, 1.0)]

        met_flag = 1 if br_met[i] == ib_i else 2
        trfi = br_trf_idx[i]
        if trfi != 0:
            trf_host_br[abs(trfi)] = (i, trfi < 0)
            continue

        yr, yi = br_y[i]
        z_pu = (-1.0 / complex(yr, yi)) if (yr != 0.0 or yi != 0.0) else 0j
        gi, bi_s, gj, bj_s = br_sh[i]
        jmp_idx = br_to_jmp[i] if i < len(br_to_jmp) else 0
        if jmp_idx > 0 and jmp_idx <= len(jmp_pq):
            jp_mw, jq_mvar = jmp_pq[jmp_idx - 1]
            jumpers.append({
                "jumper_index": jmp_idx,
                "branch_index": i + 1,
                "from_bus": from_b,
                "to_bus": to_b,
                "ckt": br_ckt[i],
                "rep_bus": bus_num[bus_rep[ib_i - 1] - 1] if (bus_rep and 1 <= ib_i <= len(bus_rep) and bus_rep[ib_i - 1] > 0) else from_b,
                "p_mw": jp_mw * sbase,
                "q_mvar": jq_mvar * sbase,
            })

        swd_slot = br_to_swd[i] if i < len(br_to_swd) else 0
        if swd_slot > 0 and nsub == 0 and nsys > 0:
            sname, stype, sstat = sys_meta.get(swd_slot, (br_name[i], 1, br_stat[i]))
            sysswd_rows.append([
                from_b, to_b, br_ckt[i].strip() or "1", z_pu.imag,
                *rates12, sstat, 1, met_flag, stype, sname,
            ])
            continue
        if swd_slot > 0 and nsub > 0 and (swd_slot <= nsys or br_ckt[i].startswith(("*", "@"))):
            sysswd_rows.append([
                from_b, to_b, br_ckt[i].strip() or "1", z_pu.imag,
                *rates12, br_stat[i], 1, met_flag, 3, br_name[i],
            ])
            continue

        ac_branches.append({
            "index": i + 1,
            "from_idx": ib_i,
            "to_idx": jb_i,
            "from_bus": from_b,
            "to_bus": to_b,
            "ckt": br_ckt[i],
            "status": br_stat[i],
            "r_pu": z_pu.real,
            "x_pu": z_pu.imag,
            "y_real_pu": yr,
            "y_imag_pu": yi,
            "b_pu": br_b[i] * 2.0,
            "gi": gi,
            "bi": bi_s,
            "gj": gj,
            "bj": bj_s,
            "ratea_mva": rates12[0],
            "rateb_mva": rates12[1],
            "ratec_mva": rates12[2],
            "rates_mva": rates12,
            "met": met_flag,
            "met_bus": bus_num[br_met[i] - 1] if 1 <= br_met[i] <= nbus else 0,
            "len": br_len[i],
            "owner": ow_pairs[0][0],
            "frac": ow_pairs[0][1],
            "owners": ow_pairs,
            "jumper_idx": jmp_idx,
            "trf_idx_signed": trfi,
            "name": br_name[i],
        })

    # Convert each xf slot into winding dict
    xf_records: dict[int, dict[str, Any]] = {}
    for ti in range(ntrf):
        host = trf_host_br.get(ti + 1)
        if host is None:
            continue
        bi, flipped = host
        ib_i, jb_i = br_ibus[bi], br_jbus[bi]
        if flipped:
            ib_i, jb_i = jb_i, ib_i
        w1_b = bus_num[ib_i - 1] if 1 <= ib_i <= nbus else 0
        w2_b = bus_num[jb_i - 1] if 1 <= jb_i <= nbus else 0
        rates12 = [rate_cols[bit][bi] if bit in rate_cols else 0.0 for bit in range(12)]
        ow_pairs = []
        op = br_first_own[bi]
        seen_o = set()
        while 1 <= op <= nbrown and op not in seen_o and len(ow_pairs) < 4:
            seen_o.add(op)
            ow_pairs.append((owners_by_slot.get(brown_id[op - 1], brown_id[op - 1]), brown_frac[op - 1]))
            op = brown_nxt[op - 1]
        if not ow_pairs:
            ow_pairs = [(1, 1.0)]

        pre0 = xf_pre[0][ti]
        cw = pre0 & 0x7
        cz = (pre0 >> 3) & 0x7
        cm = (pre0 >> 6) & 0x7
        windv1_pu = _i32_bits_to_f32(xf_pre[1][ti])
        windv2_pu = _i32_bits_to_f32(xf_pre[2][ti])
        ang1_rad = _i32_bits_to_f32(xf_pre[3][ti])
        nomv1 = _i32_bits_to_f32(xf_pre[4][ti])
        nomv2 = _i32_bits_to_f32(xf_pre[5][ti])
        sbase1 = _i32_bits_to_f32(xf_pre[6][ti]) or sbase
        if cw == 2:
            b1_kv = nomv1 if nomv1 > 0 else bus_basekv[ib_i - 1]
            b2_kv = nomv2 if nomv2 > 0 else bus_basekv[jb_i - 1]
            windv1_exp = windv1_pu * b1_kv
            windv2_exp = windv2_pu * b2_kv
        else:
            b1_kv = 1.0
            windv1_exp = windv1_pu
            windv2_exp = windv2_pu
        if cw == 2 and abs(xf_ic[ti]) == 1:
            rma1_exp = xf_rma[ti] * b1_kv
            rmi1_exp = xf_rmi[ti] * b1_kv
        else:
            rma1_exp = xf_rma[ti]
            rmi1_exp = xf_rmi[ti]

        xyr, xyi = xf_y[ti]
        z100 = (-1.0 / complex(xyr, xyi)) if (xyr != 0.0 or xyi != 0.0) else 0j
        if cz == 1:
            r_exp, x_exp = z100.real, z100.imag
        elif cz == 2:
            sc = sbase1 / sbase
            r_exp, x_exp = z100.real * sc, z100.imag * sc
        else:
            sc = sbase1 / sbase
            r_exp = z100.real * sbase * 1e6
            x_exp = math.hypot(z100.real * sc, z100.imag * sc)

        gi, bi_s, _, _ = br_sh[bi]
        if cm == 2:
            mag1_exp = gi * sbase * 1e6
            mag2_exp = math.hypot(gi, bi_s) * (sbase / sbase1)
        else:
            mag1_exp, mag2_exp = gi, bi_s

        c_idx = xf_cont[ti]
        cont_bus = 0
        if c_idx > 0 and c_idx <= nbus:
            cont_bus = bus_num[c_idx - 1]
        elif c_idx < 0 and (-c_idx) <= nbus:
            cont_bus = -bus_num[-c_idx - 1]

        xf_records[ti + 1] = {
            "trf_index": ti + 1,
            "branch_index": bi + 1,
            "tr3_idx": trf_to_3w[ti] if ti < len(trf_to_3w) else 0,
            "w1_idx": ib_i,
            "w2_idx": jb_i,
            "w1_bus": w1_b,
            "w2_bus": w2_b,
            "w1_bus_orig": w1_b,
            "w2_bus_orig": w2_b,
            "ckt": br_ckt[bi],
            "name": br_name[bi],
            "cw": cw or 1,
            "cz": cz or 1,
            "cm": cm or 1,
            "mag1": mag1_exp,
            "mag2": mag2_exp,
            "mag1_pu": gi,
            "mag2_pu": bi_s,
            "nmetr": 2 if br_met[bi] == ib_i else 1,
            "status": br_stat[bi],
            "owner": ow_pairs[0][0],
            "frac": ow_pairs[0][1],
            "owners": ow_pairs,
            "r_pu": z100.real,
            "x_pu": z100.imag,
            "sbase_mva": sbase1,
            "sbase1_mva": sbase1,
            "r_export": r_exp,
            "x_export": x_exp,
            "windv1_pu_basekv": windv1_pu,
            "windv1_export": windv1_exp,
            "nomv1_kv": nomv1,
            "ang1_deg": math.degrees(ang1_rad),
            "windv2_pu_basekv": windv2_pu,
            "windv2_export": windv2_exp,
            "nomv2_kv": nomv2,
            "rma1": rma1_exp,
            "rmi1": rmi1_exp,
            "rma1_export": rma1_exp,
            "rmi1_export": rmi1_exp,
            "vma1": xf_vma[ti],
            "vmi1": xf_vmi[ti],
            "vma1_pu": xf_vma[ti],
            "vmi1_pu": xf_vmi[ti],
            "ntp1": xf_ntp[ti],
            "tab1": xf_pre[7][ti],
            "cod1": xf_ic[ti],
            "cont1": cont_bus,
            "cr1": xf_crcx[ti][0],
            "cx1": xf_crcx[ti][1],
            "cr1_pu": xf_crcx[ti][0],
            "cx1_pu": xf_crcx[ti][1],
            "cnxa1_deg": 0.0,
            "ratea_mva": rates12[0],
            "rateb_mva": rates12[1],
            "ratec_mva": rates12[2],
            "rates_mva": rates12,
        }

    transformers_2w: list[dict[str, Any]] = []
    trf_groups_3w: dict[int, list[dict[str, Any]]] = {}
    for ti in range(ntrf):
        rec = xf_records.get(ti + 1)
        if rec is None:
            continue
        g3 = trf_to_3w[ti] if ti < len(trf_to_3w) else 0
        if g3 > 0:
            trf_groups_3w.setdefault(g3, []).append(rec)
        else:
            transformers_2w.append(rec)

    transformers_3w: list[dict[str, Any]] = []
    for k3 in range(n3w):
        wnds = trf_groups_3w.get(k3 + 1, [])
        if len(wnds) < 3:
            continue
        b1i, b2i, b3i, sbi = w3_buses[k3]
        star_b = bus_num[sbi - 1] if 1 <= sbi <= nbus else wnds[0]["w2_bus"]
        star_bus_obj = buses[sbi - 1] if 1 <= sbi <= nbus else {"vm": 1.0, "va_deg": 0.0}
        stat3 = 0 if any(w["status"] == 0 for w in wnds[:3]) else 1
        w1, w2, w3 = wnds[0], wnds[1], wnds[2]
        z12_100 = complex(w1["r_pu"] + w2["r_pu"], w1["x_pu"] + w2["x_pu"])
        z23_100 = complex(w2["r_pu"] + w3["r_pu"], w2["x_pu"] + w3["x_pu"])
        z31_100 = complex(w3["r_pu"] + w1["r_pu"], w3["x_pu"] + w1["x_pu"])
        sc12 = (w1["sbase1_mva"] / sbase) if w1["cz"] == 2 else 1.0
        sc23 = (w2["sbase1_mva"] / sbase) if w1["cz"] == 2 else 1.0
        sc31 = (w3["sbase1_mva"] / sbase) if w1["cz"] == 2 else 1.0
        transformers_3w.append({
            "index": k3 + 1,
            "bus1": bus_num[b1i - 1] if 1 <= b1i <= nbus else w1["w1_bus"],
            "bus2": bus_num[b2i - 1] if 1 <= b2i <= nbus else w2["w1_bus"],
            "bus3": bus_num[b3i - 1] if 1 <= b3i <= nbus else w3["w1_bus"],
            "star_bus": star_b,
            "vmstar": star_bus_obj["vm"],
            "anstar_deg": star_bus_obj["va_deg"],
            "ckt": w3_id[k3],
            "name": w3_name[k3],
            "stat": stat3,
            "owner": w1["owner"],
            "frac": w1["frac"],
            "mag1": w1["mag1"],
            "mag2": w1["mag2"],
            "nmetr": w1["nmetr"],
            "r12_pu": z12_100.real * sc12,
            "x12_pu": z12_100.imag * sc12,
            "sbase12_mva": w1["sbase1_mva"],
            "r23_pu": z23_100.real * sc23,
            "x23_pu": z23_100.imag * sc23,
            "sbase23_mva": w2["sbase1_mva"],
            "r31_pu": z31_100.real * sc31,
            "x31_pu": z31_100.imag * sc31,
            "sbase31_mva": w3["sbase1_mva"],
            "windings": wnds[:3],
        })

    # Area / Zone / Owner dicts (ordered in external order via perm arrays)
    areas: list[dict[str, Any]] = []
    for p in area_perm:
        idx = p - 1
        if not (0 <= idx < narea):
            continue
        aid = area_num[idx]
        isw_i = area_isw_idx[idx]
        aname = area_names[idx]
        bcnt = bus_cnt_area.get(aid, 0)
        if not aname.strip() and isw_i == 0 and bcnt == 0:
            continue
        areas.append({
            "id": aid,
            "isw": bus_num[isw_i - 1] if 1 <= isw_i <= nbus else 0,
            "pdes_mw": area_pdes[idx] * sbase,
            "ptol_mw": area_ptol[idx] * sbase,
            "name": aname,
            "bus_count_nonstar": bcnt,
        })

    zones: list[dict[str, Any]] = []
    for p in zone_perm:
        idx = p - 1
        if 0 <= idx < nzone:
            zid = zone_num[idx]
            zones.append({
                "id": zid,
                "name": zone_names[idx],
                "bus_count_nonstar": bus_cnt_zone.get(zid, 0),
            })

    owners: list[dict[str, Any]] = []
    for p in own_perm:
        idx = p - 1
        if 0 <= idx < nowner:
            oid = own_num[idx]
            owners.append({
                "id": oid,
                "name": owner_names[idx],
                "bus_count_nonstar": bus_cnt_owner.get(oid, 0),
            })

    return {
        "metadata": {
            "source_file": str(sav_path),
            "file_path": str(sav_path),
            "file_size_bytes": file_size,
            "container": container,
            "magic": container,
            "format_tag": format_tag,
            "timestamp": timestamp,
            "rev": rev_num,
            "title1": title1,
            "title2": title2,
            "sbase_mva": sbase,
            "freqb_hz": basfrq,
            "omega_rad_s": omega,
            "blowup_pu": solver_options["blowup_pu"],
            "pqbrak_pu": solver_options["pqbrak_pu"],
            "thrshz_pu": solver_options["thrshz_pu"],
            "counts": {
                "nbus": nbus,
                "nplant": nplant,
                "ngen": ngen,
                "nbr": nbr,
                "ntrf": ntrf,
                "nswsh": nswsh,
                "nload": nload,
                "nfxsh": nfxsh,
                "narea": narea,
                "nowner": nowner,
                "nzone": nzone,
                "njmp": njmp,
                "nfacts": nfacts,
                "n2tdc": n2tdc,
                "nvsc": nvsc,
                "nmtdc": nmtdc,
                "n3w": n3w,
                "nind": nind,
                "nmsline": nmsline,
                "niatrans": niatrans,
                "nsub": nsub,
            },
            "solver_options": solver_options,
            "rating_names": rating_names,
            "rating_descs": rating_descs,
            "rating_mask": rating_mask,
        },
        "buses": buses,
        "loads": loads,
        "fixed_shunts": fixed_shunts,
        "plants": plants,
        "generators": generators,
        "ac_branches": ac_branches,
        "transformers_2w": transformers_2w,
        "transformers_3w": transformers_3w,
        "areas": areas,
        "zones": zones,
        "owners": owners,
        "switched_shunts": switched_shunts,
        "jumpers": jumpers,
        "indmach": indmach_rows,
        "impcor": impcor_rows,
        "facts": facts_raw,
        "twotermdc": twotermdc_raw,
        "vscdc": vscdc_raw,
        "ntermdc": ntermdc_rows,
        "ntermdcconv": ntermdcconv_rows,
        "ntermdcbus": ntermdcbus_rows,
        "ntermdclink": ntermdclink_rows,
        "msline": msline_rows,
        "iatrans": iatrans_rows,
        "sysswd": sysswd_rows,
        "sub": sub_rows,
        "subnode": subnode_rows,
        "subswd": subswd_rows,
        "subterm": subterm_rows,
    }


def export_raw(decoded: dict[str, Any], out_path: Path) -> None:
    """Reconstruct a PSS/E v32 ASCII .raw file from decoded .sav data."""
    meta = decoded["metadata"]
    lines: list[str] = []

    lines.append(
        f"0, {meta['sbase_mva']:8.2f}, 32, 0, 0, {meta['freqb_hz']:5.2f}"
        f"     / PSS(R)E-32.1    {meta['timestamp']}"
    )
    lines.append(meta["title1"])
    lines.append(meta["title2"])

    # Bus data (exclude internal star buses created for 3W transformers)
    for b in sorted((x for x in decoded["buses"] if not x["is_star_bus"]), key=lambda x: x["num"]):
        lines.append(
            f"{b['num']:6d},'{b['name']:<12}',{b['basekv']:9.4f},{b['ide_raw']:1d},"
            f"{b['area']:4d},{b['zone']:4d},{b['owner']:4d},{b['vm']:8.5f},{b['va_deg']:9.4f}"
        )

    lines.append("0 / END OF BUS DATA, BEGIN LOAD DATA")
    for ld in sorted(decoded["loads"], key=lambda x: (x["bus"], x["id"])):
        lines.append(
            f"{ld['bus']:6d},'{ld['id']:<2}',{ld['status']:1d},{ld['area']:4d},{ld['zone']:4d},"
            f"{ld['pl_mw']:10.3f},{ld['ql_mvar']:10.3f},{ld['ip_mw']:10.3f},{ld['iq_mvar']:10.3f},"
            f"{ld['yp_mw']:10.3f},{ld['yq_mvar']:10.3f},{ld['owner']:4d},{ld['scale']:1d}"
        )

    lines.append("0 / END OF LOAD DATA, BEGIN FIXED SHUNT DATA")
    for fx in sorted(decoded["fixed_shunts"], key=lambda x: (x["bus"], x["id"])):
        lines.append(
            f"{fx['bus']:6d},'{fx['id']:<2}',{fx['status']:1d},{fx['gl_mw']:10.3f},{fx['bl_mvar']:10.3f}"
        )

    lines.append("0 / END OF FIXED SHUNT DATA, BEGIN GENERATOR DATA")
    for g in sorted(decoded["generators"], key=lambda x: (x["bus"], x["id"])):
        lines.append(
            f"{g['bus']:6d},'{g['id']:<2}',{g['pg_mw']:10.3f},{g['qg_mvar']:10.3f},"
            f"{g['qt_mvar']:10.3f},{g['qb_mvar']:10.3f},{g['vs_pu']:7.5f},{g['ireg']:6d},"
            f"{g['mbase']:10.3f},{g['zr']:12.5E},{g['zx']:12.5E},{g['rt']:12.5E},{g['xt']:12.5E},"
            f"{g['gtap']:7.5f},{g['status']:1d},{g['rmpct']:6.1f},{g['pt_mw']:10.3f},{g['pb_mw']:10.3f},"
            f"{g['owner']:4d},{g['frac']:6.4f}"
        )

    lines.append("0 / END OF GENERATOR DATA, BEGIN BRANCH DATA")
    for br in sorted(decoded["ac_branches"], key=lambda x: (x["from_bus"], x["to_bus"], x["ckt"])):
        lines.append(
            f"{br['from_bus']:6d},{br['to_bus']:6d},'{br['ckt']:<2}',"
            f"{br['r_pu']:12.5E},{br['x_pu']:12.5E},{br['b_pu']:10.5f},"
            f"{br['ratea_mva']:9.2f},{br['rateb_mva']:9.2f},{br['ratec_mva']:9.2f},"
            f"{br['gi']:10.5f},{br['bi']:10.5f},{br['gj']:10.5f},{br['bj']:10.5f},"
            f"{br['status']:1d},{br['met']:1d},{br['len']:7.2f},{br['owner']:4d},{br['frac']:6.4f}"
        )

    lines.append("0 / END OF BRANCH DATA, BEGIN TRANSFORMER DATA")
    # Write with CW=1 (pu on bus BASEKV), CZ=1 (pu on 100 MVA system base), CM=1 (pu on 100 MVA)
    # Note: 2W and 3W sorted together by (bus1, bus2, bus3, ckt)
    all_xfs: list[tuple[tuple[int, int, int, str], str, dict[str, Any]]] = []
    for xf in decoded["transformers_2w"]:
        all_xfs.append(((xf["w1_bus"], xf["w2_bus"], 0, xf["ckt"]), "2W", xf))
    for xf in decoded["transformers_3w"]:
        all_xfs.append(((xf["bus1"], xf["bus2"], xf["bus3"], xf["ckt"]), "3W", xf))
    all_xfs.sort(key=lambda item: item[0])

    for _, kind, xf in all_xfs:
        if kind == "2W":
            lines.append(
                f"{xf['w1_bus']:6d},{xf['w2_bus']:6d},     0,'{xf['ckt']:<2}',1,1,1,"
                f"{xf['mag1']:12.5E},{xf['mag2']:12.5E},{xf['nmetr']:1d},'{xf['name']:<12}',"
                f"{xf['status']:1d},{xf['owner']:4d},{xf['frac']:6.4f}"
            )
            lines.append(f"{xf['r_pu']:12.5E},{xf['x_pu']:12.5E},{xf['sbase_mva']:9.2f}")
            lines.append(
                f"{xf['windv1_pu_basekv']:7.5f},{xf['nomv1_kv']:8.3f},{xf['ang1_deg']:8.3f},"
                f"{xf['ratea_mva']:9.2f},{xf['rateb_mva']:9.2f},{xf['ratec_mva']:9.2f},"
                f"{xf['cod1']:2d},{xf['cont1']:7d},{xf['rma1']:8.5f},{xf['rmi1']:8.5f},"
                f"{xf['vma1']:8.5f},{xf['vmi1']:8.5f},{xf['ntp1']:4d},{xf['tab1']:2d},"
                f"{xf['cr1']:8.5f},{xf['cx1']:8.5f},  0.000"
            )
            lines.append(f"{xf['windv2_pu_basekv']:7.5f},{xf['nomv2_kv']:8.3f}")
        else:
            lines.append(
                f"{xf['bus1']:6d},{xf['bus2']:6d},{xf['bus3']:6d},'{xf['ckt']:<2}',1,1,1,"
                f"{xf['mag1']:12.5E},{xf['mag2']:12.5E},{xf['nmetr']:1d},'{xf['name']:<12}',"
                f"{xf['stat']:1d},{xf['owner']:4d},{xf['frac']:6.4f}"
            )
            lines.append(
                f"{xf['r12_pu']:12.5E},{xf['x12_pu']:12.5E},{xf['sbase12_mva']:9.2f},"
                f"{xf['r23_pu']:12.5E},{xf['x23_pu']:12.5E},{xf['sbase23_mva']:9.2f},"
                f"{xf['r31_pu']:12.5E},{xf['x31_pu']:12.5E},{xf['sbase31_mva']:9.2f},"
                f"{xf['vmstar']:7.5f},{xf['anstar_deg']:9.4f}"
            )
            for w in xf["windings"]:
                lines.append(
                    f"{w['windv1_pu_basekv']:7.5f},{w['nomv1_kv']:8.3f},{w['ang1_deg']:8.3f},"
                    f"{w['ratea_mva']:9.2f},{w['rateb_mva']:9.2f},{w['ratec_mva']:9.2f},"
                    f"{w['cod1']:2d},{w['cont1']:7d},{w['rma1']:8.5f},{w['rmi1']:8.5f},"
                    f"{w['vma1']:8.5f},{w['vmi1']:8.5f},{w['ntp1']:4d},{w['tab1']:2d},"
                    f"{w['cr1']:8.5f},{w['cx1']:8.5f},  0.000"
                )

    lines.append("0 / END OF TRANSFORMER DATA, BEGIN AREA DATA")
    for ar in decoded["areas"]:
        lines.append(f"{ar['id']:4d},{ar['isw']:6d},{ar['pdes_mw']:10.3f},{ar['ptol_mw']:10.3f},'{ar['name']:<12}'")

    lines.append("0 / END OF AREA DATA, BEGIN TWO-TERMINAL DC DATA")
    lines.append("0 / END OF TWO-TERMINAL DC DATA, BEGIN VSC DC LINE DATA")
    lines.append("0 / END OF VSC DC LINE DATA, BEGIN IMPEDANCE CORRECTION DATA")
    lines.append("0 / END OF IMPEDANCE CORRECTION DATA, BEGIN MULTI-TERMINAL DC DATA")
    lines.append("0 / END OF MULTI-TERMINAL DC DATA, BEGIN MULTI-SECTION LINE DATA")
    lines.append("0 / END OF MULTI-SECTION LINE DATA, BEGIN ZONE DATA")
    for zn in decoded["zones"]:
        lines.append(f"{zn['id']:4d},'{zn['name']:<12}'")

    lines.append("0 / END OF ZONE DATA, BEGIN INTER-AREA TRANSFER DATA")
    lines.append("0 / END OF INTER-AREA TRANSFER DATA, BEGIN OWNER DATA")
    for ow in decoded["owners"]:
        lines.append(f"{ow['id']:4d},'{ow['name']:<12}'")

    lines.append("0 / END OF OWNER DATA, BEGIN FACTS DEVICE DATA")
    lines.append("0 / END OF FACTS DEVICE DATA, BEGIN SWITCHED SHUNT DATA")
    for sw in sorted(decoded["switched_shunts"], key=lambda x: x["bus"]):
        blk_str = ", ".join(f"{b['steps']:2d},{b['b_mvar']:8.2f}" for b in sw["blocks"])
        lines.append(
            f"{sw['bus']:6d},{sw['modsw']:1d},{sw['adjm']:1d},{sw['stat']:1d},"
            f"{sw['vswhi']:7.5f},{sw['vswlo']:7.5f},{sw['swrem']:6d},{sw['rmpct']:6.1f},"
            f"'{sw['rmidnt']:<12}',{sw['binit_mvar']:9.2f}" + (f", {blk_str}" if blk_str else "")
        )

    lines.append("0 / END OF SWITCHED SHUNT DATA, BEGIN GNE DATA")
    lines.append("0 / END OF GNE DATA")
    lines.append("Q")

    out_path.write_text("\n".join(lines) + "\n", encoding="latin1")


def compare_against_raw(decoded: dict[str, Any], raw_path: Path) -> dict[str, Any]:
    """Compare decoded .sav records against a reference .raw file."""
    raw_lines = raw_path.read_bytes().decode("latin1").splitlines()
    sections: dict[str, list[str]] = {}
    cur = "HEADER"
    sections[cur] = []
    for line in raw_lines:
        if line.startswith("0 /"):
            cur = line.split("BEGIN ")[1].strip() if "BEGIN " in line else "END"
            sections[cur] = []
        elif line == "Q":
            break
        else:
            sections[cur].append(line)

    def sf(s: str) -> float:
        return float("nan") if "*" in s else float(s)

    sav_buses = {b["num"]: b for b in decoded["buses"] if not b["is_star_bus"]}
    bus_static_diffs = 0
    v_diffs = []
    ide_diffs = []
    for l in sections["HEADER"][3:]:
        p = [x.strip() for x in l.split(",")]
        num = int(p[0])
        sb = sav_buses[num]
        if sb["name"].strip() != p[1].strip("'").strip() or abs(sb["basekv"] - float(p[2])) > 1e-3:
            bus_static_diffs += 1
        if sb["ide_sav"] != int(p[3]):
            ide_diffs.append((num, int(p[3]), sb["ide_sav"]))
        da = abs((sb["va_deg"] - float(p[8]) + 180) % 360 - 180)
        if abs(sb["vm"] - float(p[7])) > 1e-4 or (int(p[3]) != 4 and da > 0.01):
            v_diffs.append((num, float(p[7]), sb["vm"], float(p[8]), sb["va_deg"]))

    # Loads
    sav_loads = {(x["bus"], x["id"]): x for x in decoded["loads"]}
    ld_diffs = 0
    for l in sections["LOAD DATA"]:
        p = [x.strip() for x in l.split(",")]
        sl = sav_loads[(int(p[0]), p[1].strip("'"))]
        if (
            sl["status"] != int(p[2])
            or sl["scale"] != int(p[12])
            or abs(sl["pl_mw"] - float(p[5])) > 1e-2
            or abs(sl["ql_mvar"] - float(p[6])) > 1e-2
            or abs(sl["ip_mw"] - float(p[7])) > 1e-2
            or abs(sl["iq_mvar"] - float(p[8])) > 1e-2
            or abs(sl["yp_mw"] - float(p[9])) > 1e-2
            or abs(sl["yq_mvar"] - float(p[10])) > 1e-2
        ):
            ld_diffs += 1

    # Fixed shunts
    sav_fx = {(x["bus"], x["id"]): x for x in decoded["fixed_shunts"]}
    fx_diffs = 0
    for l in sections["FIXED SHUNT DATA"]:
        p = [x.strip() for x in l.split(",")]
        sfx = sav_fx[(int(p[0]), p[1].strip("'"))]
        if sfx["status"] != int(p[2]) or abs(sfx["gl_mw"] - float(p[3])) > 1e-2 or abs(sfx["bl_mvar"] - float(p[4])) > 1e-2:
            fx_diffs += 1

    # Generators
    sav_gens = {(x["bus"], x["id"]): x for x in decoded["generators"]}
    gen_static_diffs = 0
    gen_pq_diffs = []
    for l in sections["GENERATOR DATA"]:
        p = [x.strip() for x in l.split(",")]
        sg = sav_gens[(int(p[0]), p[1].strip("'"))]
        if (
            abs(sg["qt_mvar"] - float(p[4])) > 1e-2
            or abs(sg["qb_mvar"] - float(p[5])) > 1e-2
            or abs(sg["vs_pu"] - float(p[6])) > 1e-4
            or sg["ireg"] != int(p[7])
            or abs(sg["mbase"] - float(p[8])) > 1e-2
            or sg["status"] != int(p[14])
            or abs(sg["pt_mw"] - float(p[16])) > 1e-2
            or abs(sg["pb_mw"] - float(p[17])) > 1e-2
        ):
            gen_static_diffs += 1
        if abs(sg["pg_mw"] - float(p[2])) > 1e-2 or abs(sg["qg_mvar"] - float(p[3])) > 1e-2:
            gen_pq_diffs.append((int(p[0]), p[1].strip("'"), float(p[2]), sg["pg_mw"], float(p[3]), sg["qg_mvar"]))

    # AC Branches
    sav_br = {}
    for br in decoded["ac_branches"]:
        sav_br[(br["from_bus"], br["to_bus"], br["ckt"])] = br
        sav_br[(br["to_bus"], br["from_bus"], br["ckt"])] = br
    br_diffs = 0
    for l in sections["BRANCH DATA"]:
        p = [x.strip() for x in l.split(",")]
        sb = sav_br.get((int(p[0]), int(p[1]), p[2].strip("'")))
        if not sb:
            br_diffs += 1
        else:
            exp_met = int(p[0]) if int(p[14]) == 1 else int(p[1])
            if (
                abs(sb["r_pu"] - sf(p[3])) > 1e-3
                or abs(sb["x_pu"] - sf(p[4])) > 1e-3
                or abs(sb["b_pu"] - sf(p[5])) > 1e-3
                or sb["status"] != int(p[13])
                or sb["met_bus"] != exp_met
            ):
                br_diffs += 1

    # Transformers (2W & 3W)
    sav_2w = {(x["w1_bus"], x["w2_bus"], x["ckt"]): x for x in decoded["transformers_2w"]}
    sav_3w = {(x["bus1"], x["bus2"], x["bus3"], x["ckt"]): x for x in decoded["transformers_3w"]}
    xf_lines = sections["TRANSFORMER DATA"]
    idx = 0
    xf2_diffs = 0
    xf3_diffs = 0
    while idx < len(xf_lines):
        p0 = [x.strip() for x in xf_lines[idx].split(",")]
        i, j, k = int(p0[0]), int(p0[1]), int(p0[2])
        ckt = p0[3].strip("'")
        cw = int(p0[4])
        if k == 0:
            p1 = [x.strip() for x in xf_lines[idx + 1].split(",")]
            p2 = [x.strip() for x in xf_lines[idx + 2].split(",")]
            p3 = [x.strip() for x in xf_lines[idx + 3].split(",")]
            sx = sav_2w.get((i, j, ckt))
            if not sx or sx["name"].strip() != p0[10].strip("'").strip():
                xf2_diffs += 1
            else:
                w1_exp = float(p2[0]) * (float(p2[1]) / sav_buses[i]["basekv"] if cw == 3 else 1.0)
                w2_exp = float(p3[0]) * (float(p3[1]) / sav_buses[j]["basekv"] if cw == 3 else 1.0)
                if (
                    abs(sx["r_pu"] - float(p1[0])) > 1e-3
                    or abs(sx["x_pu"] - float(p1[1])) > 1e-3
                    or abs(sx["mag1"] - float(p0[7])) > 1e-5
                    or abs(sx["mag2"] - float(p0[8])) > 1e-5
                    or abs(sx["windv1_pu_basekv"] - w1_exp) > 1e-4
                    or abs(sx["windv2_pu_basekv"] - w2_exp) > 1e-4
                    or sx["status"] != int(p0[11])
                    or sx["nmetr"] != int(p0[9])
                    or sx["cod1"] != int(p2[6])
                    or sx["cont1"] != int(p2[7])
                    or sx["ntp1"] != int(p2[12])
                ):
                    xf2_diffs += 1
            idx += 4
        else:
            p1 = [x.strip() for x in xf_lines[idx + 1].split(",")]
            sx = sav_3w.get((i, j, k, ckt))
            if (
                not sx
                or sx["name"].strip() != p0[10].strip("'").strip()
                or sx["stat"] != int(p0[11])
                or sx["nmetr"] != int(p0[9])
                or abs(sx["mag1"] - float(p0[7])) > 1e-5
                or abs(sx["mag2"] - float(p0[8])) > 1e-5
                or abs(sx["r12_pu"] - float(p1[0])) > 1e-3
                or abs(sx["x12_pu"] - float(p1[1])) > 1e-3
                or abs(sx["r23_pu"] - float(p1[3])) > 1e-3
                or abs(sx["x23_pu"] - float(p1[4])) > 1e-3
                or abs(sx["r31_pu"] - float(p1[6])) > 1e-3
                or abs(sx["x31_pu"] - float(p1[7])) > 1e-3
            ):
                xf3_diffs += 1
            idx += 5

    # Switched Shunts
    sav_sw = {x["bus"]: x for x in decoded["switched_shunts"]}
    sw_static_diffs = 0
    sw_binit_diffs = []
    for l in sections["SWITCHED SHUNT DATA"]:
        p = [x.strip() for x in l.split(",")]
        ssw = sav_sw.get(int(p[0]))
        raw_blocks = [(int(p[k]), float(p[k + 1])) for k in range(10, len(p), 2) if k + 1 < len(p)]
        sav_blocks = [(b["steps"], b["b_mvar"]) for b in ssw["blocks"]] if ssw else []
        if (
            not ssw
            or ssw["modsw"] != int(p[1])
            or abs(ssw["vswhi"] - float(p[4])) > 1e-4
            or abs(ssw["vswlo"] - float(p[5])) > 1e-4
            or len(sav_blocks) != len(raw_blocks)
            or any(a[0] != b[0] or abs(a[1] - b[1]) > 1e-2 for a, b in zip(sav_blocks, raw_blocks))
        ):
            sw_static_diffs += 1
        if ssw and abs(ssw["binit_mvar"] - float(p[9])) > 1e-2:
            sw_binit_diffs.append((int(p[0]), float(p[9]), ssw["binit_mvar"]))

    return {
        "bus_static_diffs": bus_static_diffs,
        "bus_ide_diffs_sav_vs_raw": len(ide_diffs),
        "bus_voltage_diffs_count": len(v_diffs),
        "load_diffs": ld_diffs,
        "fixed_shunt_diffs": fx_diffs,
        "gen_static_diffs": gen_static_diffs,
        "gen_pg_qg_diffs_count": len(gen_pq_diffs),
        "ac_branch_diffs": br_diffs,
        "xf_2w_diffs": xf2_diffs,
        "xf_3w_diffs": xf3_diffs,
        "swsh_static_diffs": sw_static_diffs,
        "swsh_binit_diffs": sw_binit_diffs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode PSS/E .sav binary saved case file (v32.1 & v33-v36).")
    parser.add_argument("sav", type=Path, help="Input .sav file")
    parser.add_argument("--json", type=Path, help="Output JSON file path")
    parser.add_argument("--raw", type=Path, help="Output reconstructed .raw file path")
    parser.add_argument("--compare-raw", type=Path, help="Optional reference .raw file to verify against")
    args = parser.parse_args()

    try:
        decoded = decode_sav(args.sav)
    except Exception as exc:
        raise SystemExit(str(exc)) from None
    json_out = args.json or args.sav.with_name(args.sav.stem + "_decoded.json")
    raw_out = args.raw or args.sav.with_name(args.sav.stem + "_decoded.raw")

    json_out.write_text(json.dumps(decoded, indent=2), encoding="utf-8")
    export_raw(decoded, raw_out)

    meta = decoded["metadata"]
    print(f"Decoded {args.sav.name} ({meta['file_size_bytes']} bytes)")
    print(f"  Signature : {meta['magic']} | {meta['format_tag']} | {meta['timestamp']}")
    print(f"  Titles    : {meta['title1']} / {meta['title2']}")
    print(f"  Counts    : {meta['counts']}")
    print(f"  Wrote JSON: {json_out}")
    print(f"  Wrote RAW : {raw_out}")

    if args.compare_raw:
        report = compare_against_raw(decoded, args.compare_raw)
        print("Verification vs reference RAW:")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
