#!/usr/bin/env python3
"""Convert PSS/E binary .sav files (v32.1 & v33-v36) to PSS/E v36 .rawx JSON."""

from __future__ import annotations

import argparse
import cmath
import json
import math
import sys
from pathlib import Path
from typing import Any

from .decoder import decode_sav


def _f32(val: float) -> float:
    """Clean IEEE float32 representation noise while preserving full 7-digit precision."""
    if val == 0.0:
        return 0.0
    return float(f"{val:.7g}")


def _r(val: float | None, digits: int = 4) -> float | None:
    if val is None:
        return None
    if val == 0.0:
        return 0.0
    return round(float(val), digits)


def _norm_str(val: str) -> str:
    return val.strip()


def _safe_pf(p: float, s: float) -> float:
    if s <= 1e-9:
        return 1.0 if p == 0.0 else 0.0
    return max(-1.0, min(1.0, p / s))


def _compute_power_flow_results(decoded: dict[str, Any]) -> dict[str, Any]:
    """Compute branch/transformer flows, losses, and bus KCL balances from solved .sav state."""
    sbase = float(decoded["metadata"]["sbase_mva"])
    buses = decoded["buses"]
    v_bus = {b["num"]: complex(b["vr_f64"], b["vi_f64"]) for b in buses}
    vm_bus = {b["num"]: abs(v_bus[b["num"]]) for b in buses}

    bus_stats: dict[int, dict[str, float]] = {
        b["num"]: {
            "p_gen": 0.0,
            "q_gen": 0.0,
            "p_load": 0.0,
            "q_load": 0.0,
            "p_fxsh": 0.0,
            "q_fxsh": 0.0,
            "q_swsh": 0.0,
            "p_flow": 0.0,
            "q_flow": 0.0,
        }
        for b in buses
    }

    # Generators
    gen_results: dict[int, dict[str, Any]] = {}
    for g in decoded["generators"]:
        pg = g["pg_mw"] if g["status"] == 1 else 0.0
        qg = g["qg_mvar"] if g["status"] == 1 else 0.0
        s_mva = math.hypot(pg, qg)
        at_q_lim = 1 if (
            g["status"] == 1 and (abs(qg - g["qt_mvar"]) < 1e-3 or abs(qg - g["qb_mvar"]) < 1e-3)
        ) else 0
        gen_results[g["index"]] = {
            "s_mva": s_mva,
            "pf": _safe_pf(pg, s_mva),
            "p_headroom_mw": (g["pt_mw"] - pg) if g["status"] == 1 else 0.0,
            "q_headroom_mvar": (g["qt_mvar"] - qg) if g["status"] == 1 else 0.0,
            "at_q_limit": at_q_lim,
        }
        if g["status"] == 1:
            bus_stats[g["bus"]]["p_gen"] += pg
            bus_stats[g["bus"]]["q_gen"] += qg

    # Loads (ZIP model evaluated at solved bus voltage magnitude)
    load_results: dict[int, dict[str, float]] = {}
    for ld in decoded["loads"]:
        if ld["status"] == 1:
            vm = vm_bus[ld["bus"]]
            vm2 = vm * vm
            p_eff = ld["pl_mw"] + ld["ip_mw"] * vm + ld["yp_mw"] * vm2
            q_eff = ld["ql_mvar"] + ld["iq_mvar"] * vm + ld["yq_mvar"] * vm2
        else:
            p_eff = 0.0
            q_eff = 0.0
        load_results[ld["index"]] = {
            "p_eff_mw": p_eff,
            "q_eff_mvar": q_eff,
            "s_eff_mva": math.hypot(p_eff, q_eff),
        }
        if ld["status"] == 1:
            bus_stats[ld["bus"]]["p_load"] += p_eff
            bus_stats[ld["bus"]]["q_load"] += q_eff

    # Fixed shunts
    fxsh_results: dict[int, dict[str, float]] = {}
    for fx in decoded["fixed_shunts"]:
        if fx["status"] == 1:
            vm2 = vm_bus[fx["bus"]] ** 2
            p_loss = fx["gl_mw"] * vm2
            q_gen = fx["bl_mvar"] * vm2
            bus_stats[fx["bus"]]["p_fxsh"] += p_loss
            bus_stats[fx["bus"]]["q_fxsh"] += q_gen
        else:
            p_loss = 0.0
            q_gen = 0.0
        fxsh_results[fx["index"]] = {"p_loss_mw": p_loss, "q_gen_mvar": q_gen}

    # Switched shunts
    swsh_results: dict[int, dict[str, float]] = {}
    for sw in decoded["switched_shunts"]:
        b_list = [blk["steps"] * blk["b_mvar"] for blk in sw["blocks"]]
        b_min = sum(x for x in b_list if x < 0)
        b_max = sum(x for x in b_list if x > 0)
        q_actual = (sw["binit_mvar"] * (vm_bus[sw["bus"]] ** 2)) if sw["stat"] == 1 else 0.0
        swsh_results[sw["index"]] = {
            "q_actual_mvar": q_actual,
            "b_min_mvar": b_min,
            "b_max_mvar": b_max,
        }
        if sw["stat"] == 1:
            bus_stats[sw["bus"]]["q_swsh"] += q_actual

    jmp_by_idx = {j["jumper_index"]: j for j in decoded.get("jumpers", [])}

    # AC branches
    ac_results: dict[int, dict[str, Any]] = {}
    unified_flows: list[dict[str, Any]] = []
    tot_ac_loss_p = 0.0
    tot_ac_loss_q = 0.0

    for br in decoded["ac_branches"]:
        fb = br["from_bus"]
        tb = br["to_bus"]
        ratea = br["ratea_mva"]
        if br["status"] == 0:
            res = {
                "is_jumper": 1 if br["jumper_idx"] > 0 else 0,
                "p_from_mw": 0.0,
                "q_from_mvar": 0.0,
                "s_from_mva": 0.0,
                "i_from_pu": 0.0,
                "p_to_mw": 0.0,
                "q_to_mvar": 0.0,
                "s_to_mva": 0.0,
                "i_to_pu": 0.0,
                "s_max_mva": 0.0,
                "loading_pct": 0.0,
                "p_loss_mw": 0.0,
                "q_loss_mvar": 0.0,
            }
        elif br["jumper_idx"] > 0 and br["jumper_idx"] in jmp_by_idx:
            # PSS/E merges zero-impedance bus-tie buses into one node and saves solved flow separately
            jf = jmp_by_idx[br["jumper_idx"]]
            s_ij = complex(jf["p_mw"], jf["q_mvar"])
            s_ji = -s_ij
            vm_i = max(vm_bus[fb], 1e-6)
            vm_j = max(vm_bus[tb], 1e-6)
            s_from = abs(s_ij)
            s_to = abs(s_ji)
            s_max = max(s_from, s_to)
            bus_stats[fb]["p_flow"] += s_ij.real
            bus_stats[fb]["q_flow"] += s_ij.imag
            bus_stats[tb]["p_flow"] += s_ji.real
            bus_stats[tb]["q_flow"] += s_ji.imag
            res = {
                "is_jumper": 1,
                "p_from_mw": s_ij.real,
                "q_from_mvar": s_ij.imag,
                "s_from_mva": s_from,
                "i_from_pu": (s_from / sbase) / vm_i,
                "p_to_mw": s_ji.real,
                "q_to_mvar": s_ji.imag,
                "s_to_mva": s_to,
                "i_to_pu": (s_to / sbase) / vm_j,
                "s_max_mva": s_max,
                "loading_pct": (100.0 * s_max / ratea) if ratea > 0 else 0.0,
                "p_loss_mw": 0.0,
                "q_loss_mvar": 0.0,
            }
        else:
            vi = v_bus[fb]
            vj = v_bus[tb]
            y = complex(-br["y_real_pu"], -br["y_imag_pu"])
            bh = complex(0.0, br["b_pu"] / 2.0)
            i_ij = (y + bh + complex(br["gi"], br["bi"])) * vi - y * vj
            i_ji = (y + bh + complex(br["gj"], br["bj"])) * vj - y * vi
            s_ij = sbase * vi * i_ij.conjugate()
            s_ji = sbase * vj * i_ji.conjugate()
            loss = s_ij + s_ji
            tot_ac_loss_p += loss.real
            tot_ac_loss_q += loss.imag
            bus_stats[fb]["p_flow"] += s_ij.real
            bus_stats[fb]["q_flow"] += s_ij.imag
            bus_stats[tb]["p_flow"] += s_ji.real
            bus_stats[tb]["q_flow"] += s_ji.imag
            s_from = abs(s_ij)
            s_to = abs(s_ji)
            s_max = max(s_from, s_to)
            res = {
                "is_jumper": 0,
                "p_from_mw": s_ij.real,
                "q_from_mvar": s_ij.imag,
                "s_from_mva": s_from,
                "i_from_pu": abs(i_ij),
                "p_to_mw": s_ji.real,
                "q_to_mvar": s_ji.imag,
                "s_to_mva": s_to,
                "i_to_pu": abs(i_ji),
                "s_max_mva": s_max,
                "loading_pct": (100.0 * s_max / ratea) if ratea > 0 else 0.0,
                "p_loss_mw": loss.real,
                "q_loss_mvar": loss.imag,
            }
        ac_results[br["index"]] = res
        unified_flows.append({
            "sav_br_idx": br["index"],
            "elem_type": "JUMPER" if res["is_jumper"] else "ACLINE",
            "ibus": fb,
            "jbus": tb,
            "kbus": 0,
            "ckt": _norm_str(br["ckt"]),
            "name": "",
            "stat": br["status"],
            "p_from_mw": res["p_from_mw"],
            "q_from_mvar": res["q_from_mvar"],
            "s_from_mva": res["s_from_mva"],
            "p_to_mw": res["p_to_mw"],
            "q_to_mvar": res["q_to_mvar"],
            "s_to_mva": res["s_to_mva"],
            "ratea_mva": ratea,
            "loading_pct": res["loading_pct"],
            "p_loss_mw": res["p_loss_mw"],
            "q_loss_mvar": res["q_loss_mvar"],
        })

    def solve_winding_flow(w: dict[str, Any], force_off: bool = False) -> dict[str, float]:
        if force_off or w["status"] == 0:
            return {
                "p1": 0.0, "q1": 0.0, "s1": 0.0,
                "p2": 0.0, "q2": 0.0, "s2": 0.0,
                "p_loss": 0.0, "q_loss": 0.0,
                "loading_pct": 0.0,
            }
        vi = v_bus[w["w1_bus"]]
        vj = v_bus[w["w2_bus"]]
        y = 1.0 / complex(w["r_pu"], w["x_pu"])
        t1 = w["windv1_pu_basekv"] * cmath.exp(1j * math.radians(w["ang1_deg"]))
        t2 = w["windv2_pu_basekv"]
        i_12_p = (vi / t1 - vj / t2) * y
        i_1 = i_12_p / t1.conjugate() + complex(w.get("mag1_pu", w["mag1"]), w.get("mag2_pu", w["mag2"])) * vi
        i_2 = -i_12_p / t2.conjugate()
        s_1 = sbase * vi * i_1.conjugate()
        s_2 = sbase * vj * i_2.conjugate()
        loss = s_1 + s_2
        bus_stats[w["w1_bus"]]["p_flow"] += s_1.real
        bus_stats[w["w1_bus"]]["q_flow"] += s_1.imag
        bus_stats[w["w2_bus"]]["p_flow"] += s_2.real
        bus_stats[w["w2_bus"]]["q_flow"] += s_2.imag
        s1_abs = abs(s_1)
        s2_abs = abs(s_2)
        s_max = max(s1_abs, s2_abs)
        ratea = w["ratea_mva"]
        return {
            "p1": s_1.real, "q1": s_1.imag, "s1": s1_abs,
            "p2": s_2.real, "q2": s_2.imag, "s2": s2_abs,
            "p_loss": loss.real, "q_loss": loss.imag,
            "loading_pct": (100.0 * s_max / ratea) if ratea > 0 else 0.0,
        }

    # 2W Transformers
    xf2_results: dict[int, dict[str, Any]] = {}
    tot_2w_loss_p = 0.0
    tot_2w_loss_q = 0.0
    for xf in decoded["transformers_2w"]:
        wf = solve_winding_flow(xf)
        tot_2w_loss_p += wf["p_loss"]
        tot_2w_loss_q += wf["q_loss"]
        s1, s2 = wf["s1"], wf["s2"]
        ratea = xf["ratea_mva"]
        l1 = (100.0 * s1 / ratea) if ratea > 0 else 0.0
        l2 = (100.0 * s2 / ratea) if ratea > 0 else 0.0
        xf2_results[xf["trf_index"]] = {
            "p_w1_mw": wf["p1"], "q_w1_mvar": wf["q1"], "s_w1_mva": s1,
            "p_w2_mw": wf["p2"], "q_w2_mvar": wf["q2"], "s_w2_mva": s2,
            "p_w3_mw": None, "q_w3_mvar": None, "s_w3_mva": None,
            "loading_w1_pct": l1, "loading_w2_pct": l2, "loading_w3_pct": None,
            "loading_max_pct": max(l1, l2),
            "p_loss_mw": wf["p_loss"], "q_loss_mvar": wf["q_loss"],
            "max_s_mva": max(s1, s2),
        }
        unified_flows.append({
            "sav_br_idx": xf["branch_index"],
            "elem_type": "XFMR2W",
            "ibus": xf["w1_bus"],
            "jbus": xf["w2_bus"],
            "kbus": 0,
            "ckt": _norm_str(xf["ckt"]),
            "name": _norm_str(xf["name"]),
            "stat": xf["status"],
            "p_from_mw": wf["p1"],
            "q_from_mvar": wf["q1"],
            "s_from_mva": s1,
            "p_to_mw": wf["p2"],
            "q_to_mvar": wf["q2"],
            "s_to_mva": s2,
            "ratea_mva": ratea,
            "loading_pct": max(l1, l2),
            "p_loss_mw": wf["p_loss"],
            "q_loss_mvar": wf["q_loss"],
        })

    # 3W Transformers
    xf3_results: dict[int, dict[str, Any]] = {}
    tot_3w_loss_p = 0.0
    tot_3w_loss_q = 0.0
    for t3 in decoded["transformers_3w"]:
        off = t3["stat"] == 0
        wfs = [solve_winding_flow(w, force_off=off) for w in t3["windings"]]
        loss_p = sum(x["p_loss"] for x in wfs)
        loss_q = sum(x["q_loss"] for x in wfs)
        tot_3w_loss_p += loss_p
        tot_3w_loss_q += loss_q
        ls = [
            (100.0 * wfs[k]["s1"] / t3["windings"][k]["ratea_mva"])
            if t3["windings"][k]["ratea_mva"] > 0 else 0.0
            for k in range(3)
        ]
        xf3_results[t3["index"]] = {
            "p_w1_mw": wfs[0]["p1"], "q_w1_mvar": wfs[0]["q1"], "s_w1_mva": wfs[0]["s1"],
            "p_w2_mw": wfs[1]["p1"], "q_w2_mvar": wfs[1]["q1"], "s_w2_mva": wfs[1]["s1"],
            "p_w3_mw": wfs[2]["p1"], "q_w3_mvar": wfs[2]["q1"], "s_w3_mva": wfs[2]["s1"],
            "loading_w1_pct": ls[0], "loading_w2_pct": ls[1], "loading_w3_pct": ls[2],
            "loading_max_pct": max(ls),
            "p_loss_mw": loss_p, "q_loss_mvar": loss_q,
            "max_s_mva": max(x["s1"] for x in wfs),
        }
        for k, (w, wf) in enumerate(zip(t3["windings"], wfs), start=1):
            unified_flows.append({
                "sav_br_idx": w["branch_index"],
                "elem_type": f"XFMR3W_W{k}",
                "ibus": w["w1_bus"],
                "jbus": w["w2_bus"],
                "kbus": t3["index"],
                "ckt": _norm_str(w["ckt"]),
                "name": _norm_str(w["name"]),
                "stat": 0 if off else w["status"],
                "p_from_mw": wf["p1"],
                "q_from_mvar": wf["q1"],
                "s_from_mva": wf["s1"],
                "p_to_mw": wf["p2"],
                "q_to_mvar": wf["q2"],
                "s_to_mva": wf["s2"],
                "ratea_mva": w["ratea_mva"],
                "loading_pct": ls[k - 1],
                "p_loss_mw": wf["p_loss"],
                "q_loss_mvar": wf["q_loss"],
            })

    # Per-bus mismatches
    bus_mismatch_map: dict[int, tuple[float, float, float]] = {}
    for b in buses:
        bn = b["num"]
        st = bus_stats[bn]
        p_inj = st["p_gen"] - st["p_load"] - st["p_fxsh"]
        q_inj = st["q_gen"] - st["q_load"] + st["q_fxsh"] + st["q_swsh"]
        dp = p_inj - st["p_flow"]
        dq = q_inj - st["q_flow"]
        ds = math.hypot(dp, dq)
        bus_mismatch_map[bn] = (dp, dq, ds)

    return {
        "bus_stats": bus_stats,
        "bus_mismatch": bus_mismatch_map,
        "gen_results": gen_results,
        "load_results": load_results,
        "fxsh_results": fxsh_results,
        "swsh_results": swsh_results,
        "ac_results": ac_results,
        "xf2_results": xf2_results,
        "xf3_results": xf3_results,
        "unified_flows": unified_flows,
        "totals": {
            "p_gen_mw": sum(x["p_gen"] for x in bus_stats.values()),
            "q_gen_mvar": sum(x["q_gen"] for x in bus_stats.values()),
            "p_load_mw": sum(x["p_load"] for x in bus_stats.values()),
            "q_load_mvar": sum(x["q_load"] for x in bus_stats.values()),
            "p_fxsh_mw": sum(x["p_fxsh"] for x in bus_stats.values()),
            "q_fxsh_mvar": sum(x["q_fxsh"] for x in bus_stats.values()),
            "q_swsh_mvar": sum(x["q_swsh"] for x in bus_stats.values()),
            "ac_loss_p_mw": tot_ac_loss_p,
            "ac_loss_q_mvar": tot_ac_loss_q,
            "xf2_loss_p_mw": tot_2w_loss_p,
            "xf2_loss_q_mvar": tot_2w_loss_q,
            "xf3_loss_p_mw": tot_3w_loss_p,
            "xf3_loss_q_mvar": tot_3w_loss_q,
            "total_br_loss_p_mw": tot_ac_loss_p + tot_2w_loss_p + tot_3w_loss_p,
            "total_br_loss_q_mvar": tot_ac_loss_q + tot_2w_loss_q + tot_3w_loss_q,
        },
    }


def build_rawx_from_sav(decoded: dict[str, Any]) -> dict[str, Any]:
    """Build PSS/E v36 .rawx JSON structure with standard + extended .sav fields & results."""
    meta = decoded["metadata"]
    sopt = meta["solver_options"]
    pf = _compute_power_flow_results(decoded)
    bus_by_num = {b["num"]: b for b in decoded["buses"]}
    plant_by_idx = {p["index"]: p for p in decoded["plants"]}
    gen_by_bus_cnt: dict[int, tuple[int, int]] = {}
    for g in decoded["generators"]:
        tot, act = gen_by_bus_cnt.get(g["bus"], (0, 0))
        gen_by_bus_cnt[g["bus"]] = (tot + 1, act + (1 if g["status"] == 1 else 0))

    # Build area / zone / owner aggregates over physical (non-star) buses
    area_agg: dict[int, list[float]] = {}
    zone_agg: dict[int, list[float]] = {}
    owner_agg: dict[int, list[float]] = {}
    for b in decoded["buses"]:
        if b["is_star_bus"]:
            continue
        st = pf["bus_stats"][b["num"]]
        vals = [st["p_gen"], st["q_gen"], st["p_load"], st["q_load"], st["q_fxsh"], st["q_swsh"]]
        for d, key in ((area_agg, b["area"]), (zone_agg, b["zone"]), (owner_agg, b["owner"])):
            cur_v = d.setdefault(key, [0.0] * 6)
            for idx_v, v in enumerate(vals):
                cur_v[idx_v] += v

    net: dict[str, dict[str, Any]] = {}

    # 1..7: Case & solver control tables
    net["caseid"] = {
        "fields": [
            "ic", "sbase", "rev", "xfrrat", "nxfrat", "basfrq", "title1", "title2",
            "sav_magic", "sav_format", "sav_timestamp", "sav_file_bytes", "omega_rad_s",
        ],
        "data": [
            0, _f32(meta["sbase_mva"]), 36, 0, 1, _f32(meta["freqb_hz"]),
            meta["title1"], meta["title2"],
            meta["magic"], meta["format_tag"], meta["timestamp"].strip(),
            meta["file_size_bytes"], _f32(meta["omega_rad_s"]),
        ],
    }
    net["general"] = {
        "fields": ["thrshz", "pqbrak", "blowup", "maxisollvls", "camaxreptsln", "chkdupcntlbl"],
        "data": [
            _f32(sopt["thrshz_pu"]), _f32(sopt["pqbrak_pu"]), _f32(sopt["blowup_pu"]),
            sopt.get("maxisollvls", 4), sopt.get("camaxreptsln", 20), sopt.get("chkdupcntlbl", 0),
        ],
    }
    net["gauss"] = {
        "fields": ["itmx", "accp", "accq", "accm", "tol"],
        "data": [sopt["itmx"], _f32(sopt["accp"]), _f32(sopt["accq"]), _f32(sopt["accm"]), _f32(sopt["tol_gauss_pu"])],
    }
    net["newton"] = {
        "fields": ["itmxn", "accn", "toln", "vctolq", "vctolv", "dvlim", "ndvfct"],
        "data": [
            sopt["itmxn"], _f32(sopt["accn"]), _f32(sopt["toln_mw"]),
            _f32(sopt["vctolq_mvar"]), _f32(sopt["vctolv_pu"]),
            _f32(sopt["dvlim_pu"]), _f32(sopt["ndvfct"]),
        ],
    }
    net["adjust"] = {
        "fields": ["adjthr", "acctap", "taplim", "swvbnd", "mxtpss", "mxswim"],
        "data": [
            _f32(sopt["adjthr_pu"]), _f32(sopt["acctap"]), _f32(sopt["taplim_pu"]),
            _f32(sopt["swvbnd_mvar"]), sopt.get("mxtpss", 99), sopt.get("mxswim", 10),
        ],
    }
    net["tysl"] = {
        "fields": ["itmxty", "accty", "tolty"],
        "data": [sopt["itmxty"], _f32(sopt["accty"]), _f32(sopt["tolty_pu"])],
    }
    net["solver"] = {
        "fields": ["method", "actaps", "areain", "phshft", "dctaps", "swshnt", "flatst", "varlim", "nondiv"],
        "data": ["FNSL", 0, 0, 0, 1, 0, 0, 99, 0],
    }
    net["rating"] = {
        "fields": ["irate", "name", "desc"],
        "data": [[i, f"RATE{i}", f"RATING SET {i}"] for i in range(1, 13)],
    }
    net["swdratnam"] = {
        "fields": ["irate", "rnam", "rtyp", "unit", "desc"],
        "data": [[i, f"RATE{i}", 0, "MVA", f"SWD RATING SET {i}"] for i in range(1, 13)],
    }

    # 10: bus (physical buses + solved .sav voltages + .sav internal pointers & KCL results)
    phys_buses = sorted((b for b in decoded["buses"] if not b["is_star_bus"]), key=lambda x: x["num"])
    bus_rows = []
    for b in phys_buses:
        bn = b["num"]
        st = pf["bus_stats"][bn]
        dp, dq, ds = pf["bus_mismatch"][bn]
        bus_rows.append([
            bn, _norm_str(b["name"]), _f32(b["basekv"]), b["ide_raw"],
            b["area"], b["zone"], b["owner"],
            _r(b["vm"], 6), _r(b["va_deg"], 5),
            1.1, 0.9, 1.1, 0.9,
            # Extended .sav fields & solved nodal results
            b["ide_sav"], b["index"],
            b["vr_f64"], b["vi_f64"], _f32(b["vr_f32"]), _f32(b["vi_f32"]),
            b["rep_bus"], b["jumper_peer_bus"], b["plant_idx"], b["swsh_idx"],
            b["num_order"], b["name_order"], b["opt_perm"], b["opt_inv"],
            _r(st["p_gen"], 4), _r(st["q_gen"], 4),
            _r(st["p_load"], 4), _r(st["q_load"], 4),
            _r(st["p_fxsh"], 4), _r(st["q_fxsh"], 4), _r(st["q_swsh"], 4),
            _r(st["p_flow"], 4), _r(st["q_flow"], 4),
            _r(dp, 5), _r(dq, 5), _r(ds, 5),
        ])
    net["bus"] = {
        "fields": [
            "ibus", "name", "baskv", "ide", "area", "zone", "owner", "vm", "va",
            "nvhi", "nvlo", "evhi", "evlo",
            "ide_sav", "sav_bus_idx", "vr_f64", "vi_f64", "vr_f32", "vi_f32",
            "rep_bus", "jumper_peer_bus", "plant_idx", "swsh_idx",
            "num_order", "name_order", "opt_perm", "opt_inv",
            "p_gen_mw", "q_gen_mvar", "p_load_mw", "q_load_mvar",
            "p_fxsh_mw", "q_fxsh_mvar", "q_swsh_mvar",
            "p_flow_mw", "q_flow_mvar", "p_mismatch_mw", "q_mismatch_mvar", "s_mismatch_mva",
        ],
        "data": bus_rows,
    }

    # 11: load
    load_rows = []
    for ld in sorted(decoded["loads"], key=lambda x: (x["bus"], x["id"])):
        lr = pf["load_results"][ld["index"]]
        load_rows.append([
            ld["bus"], _norm_str(ld["id"]), ld["status"], ld["area"], ld["zone"],
            _f32(ld["pl_mw"]), _f32(ld["ql_mvar"]), _f32(ld["ip_mw"]),
            _f32(ld["iq_mvar"]), _f32(ld["yp_mw"]), _f32(ld["yq_mvar"]),
            ld["owner"], ld["scale"], ld.get("intrpt", 0),
            _f32(ld.get("dgen_mw", 0.0)), _f32(ld.get("dgen_mvar", 0.0)), ld.get("dgenm", 0), "", "",
            ld["index"], _r(lr["p_eff_mw"], 4), _r(lr["q_eff_mvar"], 4), _r(lr["s_eff_mva"], 4),
        ])
    net["load"] = {
        "fields": [
            "ibus", "loadid", "stat", "area", "zone", "pl", "ql", "ip", "iq", "yp", "yq",
            "owner", "scale", "intrpt", "dgenp", "dgenq", "dgenm", "loadtype", "name",
            "sav_idx", "p_eff_mw", "q_eff_mvar", "s_eff_mva",
        ],
        "data": load_rows,
    }

    # 12: fixshunt
    fx_rows = []
    for fx in sorted(decoded["fixed_shunts"], key=lambda x: (x["bus"], x["id"])):
        fxr = pf["fxsh_results"][fx["index"]]
        fx_rows.append([
            fx["bus"], _norm_str(fx["id"]), fx["status"],
            _f32(fx["gl_mw"]), _f32(fx["bl_mvar"]), "",
            fx["index"], _r(fxr["p_loss_mw"], 4), _r(fxr["q_gen_mvar"], 4),
        ])
    net["fixshunt"] = {
        "fields": [
            "ibus", "shntid", "stat", "gl", "bl", "name",
            "sav_idx", "p_loss_mw", "q_gen_mvar",
        ],
        "data": fx_rows,
    }

    net["voltagedroop"] = {
        "fields": ["name", "status", "regbus", "qdb", "qmin", "qmax", "vdblow", "vdbhigh", "vlow", "vhigh"],
        "data": [],
    }

    # 14: generator
    gen_rows = []
    for g in sorted(decoded["generators"], key=lambda x: (x["bus"], x["id"])):
        gr = pf["gen_results"][g["index"]]
        b = bus_by_num[g["bus"]]
        pl = plant_by_idx.get(b["plant_idx"])
        g_ow = g.get("owners") or [(g["owner"], g["frac"])]
        g_ow_cols: list[Any] = []
        for k_ow in range(4):
            if k_ow < len(g_ow):
                g_ow_cols.extend([g_ow[k_ow][0], _f32(g_ow[k_ow][1])])
            else:
                g_ow_cols.extend([None, None])
        gen_rows.append([
            g["bus"], _norm_str(g["id"]),
            _f32(g["pg_mw"]), _f32(g["qg_mvar"]), _f32(g["qt_mvar"]), _f32(g["qb_mvar"]),
            _f32(g["vs_pu"]), g["ireg"], 0, _f32(g["mbase"]),
            _f32(g["zr"]), _f32(g["zx"]), _f32(g["rt"]), _f32(g["xt"]), _f32(g["gtap"]),
            g["status"], _f32(g["rmpct"]), _f32(g["pt_mw"]), _f32(g["pb_mw"]), 0,
            *g_ow_cols,
            g["wmod"], _f32(g["wpf"]), "", "",
            g["index"], _r(gr["s_mva"], 4), _r(gr["pf"], 5),
            _r(gr["p_headroom_mw"], 4), _r(gr["q_headroom_mvar"], 4),
            gr["at_q_limit"], b["ide_sav"],
            _f32(pl["vs_pu"]) if pl else _f32(g["vs_pu"]),
            _f32(pl["rmpct"]) if pl else _f32(g["rmpct"]),
        ])
    net["generator"] = {
        "fields": [
            "ibus", "machid", "pg", "qg", "qt", "qb", "vs", "ireg", "nreg", "mbase",
            "zr", "zx", "rt", "xt", "gtap", "stat", "rmpct", "pt", "pb", "baslod",
            "o1", "f1", "o2", "f2", "o3", "f3", "o4", "f4", "wmod", "wpf", "droopname", "name",
            "sav_idx", "s_mva", "pf", "p_headroom_mw", "q_headroom_mvar",
            "at_q_limit", "bus_ide_sav", "plant_vs_pu", "plant_rmpct",
        ],
        "data": gen_rows,
    }

    net["swdratset"] = {
        "fields": ["rsetnam", "desc"] + [f"rate{i}" for i in range(1, 13)],
        "data": [],
    }

    # 16: acline
    ac_rows = []
    for br in sorted(decoded["ac_branches"], key=lambda x: (x["from_bus"], x["to_bus"], x["ckt"])):
        ar = pf["ac_results"][br["index"]]
        rates12 = br.get("rates_mva") or [br["ratea_mva"], br["rateb_mva"], br["ratec_mva"], *[0.0] * 9]
        ow_list = br.get("owners") or [(br["owner"], br["frac"])]
        ow_cols: list[Any] = []
        for k_ow in range(4):
            if k_ow < len(ow_list):
                ow_cols.extend([ow_list[k_ow][0], _f32(ow_list[k_ow][1])])
            else:
                ow_cols.extend([None, None])
        ac_rows.append([
            br["from_bus"], br["to_bus"], _norm_str(br["ckt"]),
            _f32(br["r_pu"]), _f32(br["x_pu"]), _f32(br["b_pu"]), _norm_str(br.get("name", "")),
            *[_f32(rates12[k]) for k in range(12)],
            _f32(br["gi"]), _f32(br["bi"]), _f32(br["gj"]), _f32(br["bj"]),
            br["status"], 0, br["met"], _f32(br["len"]),
            *ow_cols,
            br["index"], ar["is_jumper"], br["jumper_idx"],
            _r(ar["p_from_mw"], 4), _r(ar["q_from_mvar"], 4), _r(ar["s_from_mva"], 4), _r(ar["i_from_pu"], 6),
            _r(ar["p_to_mw"], 4), _r(ar["q_to_mvar"], 4), _r(ar["s_to_mva"], 4), _r(ar["i_to_pu"], 6),
            _r(ar["s_max_mva"], 4), _r(ar["loading_pct"], 2),
            _r(ar["p_loss_mw"], 5), _r(ar["q_loss_mvar"], 5),
        ])
    net["acline"] = {
        "fields": [
            "ibus", "jbus", "ckt", "rpu", "xpu", "bpu", "name",
            *[f"rate{i}" for i in range(1, 13)],
            "gi", "bi", "gj", "bj", "stat", "bp", "met", "len",
            "o1", "f1", "o2", "f2", "o3", "f3", "o4", "f4",
            "sav_idx", "is_jumper", "jumper_idx",
            "p_from_mw", "q_from_mvar", "s_from_mva", "i_from_pu",
            "p_to_mw", "q_to_mvar", "s_to_mva", "i_to_pu",
            "s_max_mva", "loading_pct", "p_loss_mw", "q_loss_mvar",
        ],
        "data": ac_rows,
    }

    net["sysswd"] = {
        "fields": ["ibus", "jbus", "ckt", "xpu", "rsetnam", "stat", "nstat", "met", "stype", "name"],
        "data": [],
    }

    # 18: transformer (2W + 3W sorted uniformly by bus1, bus2, bus3, ckt)
    def wdg_block(w: dict[str, Any] | None, include_extended: bool = True) -> list[Any]:
        if w is None:
            return [None] * 27
        rates12 = w.get("rates_mva") or [w["ratea_mva"], w["rateb_mva"], w["ratec_mva"], *([0.0] * 9)]
        rates = [_f32(rates12[k]) for k in range(12)]
        if not include_extended:
            # 2W winding 2 only fills windv2, nomv2, leaving remaining 25 fields None (matching bench.rawx)
            return [_f32(w.get("windv2_export", w["windv2_pu_basekv"])), _f32(w["nomv2_kv"]), *([None] * 25)]
        return [
            _f32(w.get("windv1_export", w["windv1_pu_basekv"])), _f32(w["nomv1_kv"]), _f32(w["ang1_deg"]),
            *rates,
            w["cod1"], w["cont1"], 0,
            _f32(w.get("rma1_export", w["rma1"])), _f32(w.get("rmi1_export", w["rmi1"])),
            _f32(w["vma1"]), _f32(w["vmi1"]),
            w["ntp1"], w["tab1"], _f32(w["cr1"]), _f32(w["cx1"]), _f32(w.get("cnxa1_deg", 0.0)),
        ]

    def _xf_ow_cols(src: dict[str, Any]) -> list[Any]:
        ow_list = src.get("owners") or [(src["owner"], src["frac"])]
        cols: list[Any] = []
        for k_ow in range(4):
            if k_ow < len(ow_list):
                cols.extend([ow_list[k_ow][0], _f32(ow_list[k_ow][1])])
            else:
                cols.extend([0, 1.0])
        return cols

    all_xfs: list[tuple[tuple[int, int, int, str], str, dict[str, Any]]] = []
    for xf in decoded["transformers_2w"]:
        all_xfs.append(((xf["w1_bus"], xf["w2_bus"], 0, _norm_str(xf["ckt"])), "2W", xf))
    for xf in decoded["transformers_3w"]:
        all_xfs.append(((xf["bus1"], xf["bus2"], xf["bus3"], _norm_str(xf["ckt"])), "3W", xf))
    all_xfs.sort(key=lambda item: item[0])

    xf_rows = []
    for _, kind, xf in all_xfs:
        if kind == "2W":
            xr = pf["xf2_results"][xf["trf_index"]]
            row = [
                xf["w1_bus"], xf["w2_bus"], 0, _norm_str(xf["ckt"]),
                xf.get("cw", 1), xf.get("cz", 1), xf.get("cm", 1),
                _f32(xf["mag1"]), _f32(xf["mag2"]), xf["nmetr"],
                _norm_str(xf["name"]), xf["status"],
                *_xf_ow_cols(xf),
                _norm_str(xf.get("vecgrp", "")), None,
                _f32(xf.get("r_export", xf["r_pu"])), _f32(xf.get("x_export", xf["x_pu"])), _f32(xf["sbase_mva"]),
                None, None, None, None, None, None, None, None,
                *wdg_block(xf, include_extended=True),
                *wdg_block(xf, include_extended=False),
                *wdg_block(None),
                # Extended .sav & solved flow fields
                xf["trf_index"], 0, 0,
                _r(xr["p_w1_mw"], 4), _r(xr["q_w1_mvar"], 4), _r(xr["s_w1_mva"], 4),
                _r(xr["p_w2_mw"], 4), _r(xr["q_w2_mvar"], 4), _r(xr["s_w2_mva"], 4),
                None, None, None,
                _r(xr["loading_w1_pct"], 2), _r(xr["loading_w2_pct"], 2), None,
                _r(xr["loading_max_pct"], 2), _r(xr["p_loss_mw"], 5), _r(xr["q_loss_mvar"], 5),
                _r(xr["max_s_mva"], 4),
            ]
        else:
            xr = pf["xf3_results"][xf["index"]]
            w1, w2, w3 = xf["windings"]
            row = [
                xf["bus1"], xf["bus2"], xf["bus3"], _norm_str(xf["ckt"]),
                w1.get("cw", 1), w1.get("cz", 1), w1.get("cm", 1),
                _f32(xf["mag1"]), _f32(xf["mag2"]), xf["nmetr"],
                _norm_str(xf["name"]), xf["stat"],
                *_xf_ow_cols(w1),
                _norm_str(xf.get("vecgrp", "")), 1,
                _f32(xf["r12_pu"]), _f32(xf["x12_pu"]), _f32(xf["sbase12_mva"]),
                _f32(xf["r23_pu"]), _f32(xf["x23_pu"]), _f32(xf["sbase23_mva"]),
                _f32(xf["r31_pu"]), _f32(xf["x31_pu"]), _f32(xf["sbase31_mva"]),
                _r(xf["vmstar"], 6), _r(xf["anstar_deg"], 5),
                *wdg_block(w1, include_extended=True),
                *wdg_block(w2, include_extended=True),
                *wdg_block(w3, include_extended=True),
                # Extended .sav & solved flow fields
                w1["trf_index"], xf["index"], xf["star_bus"],
                _r(xr["p_w1_mw"], 4), _r(xr["q_w1_mvar"], 4), _r(xr["s_w1_mva"], 4),
                _r(xr["p_w2_mw"], 4), _r(xr["q_w2_mvar"], 4), _r(xr["s_w2_mva"], 4),
                _r(xr["p_w3_mw"], 4), _r(xr["q_w3_mvar"], 4), _r(xr["s_w3_mva"], 4),
                _r(xr["loading_w1_pct"], 2), _r(xr["loading_w2_pct"], 2), _r(xr["loading_w3_pct"], 2),
                _r(xr["loading_max_pct"], 2), _r(xr["p_loss_mw"], 5), _r(xr["q_loss_mvar"], 5),
                _r(xr["max_s_mva"], 4),
            ]
        xf_rows.append(row)

    def _wdg_fields(k: int) -> list[str]:
        return [
            f"windv{k}", f"nomv{k}", f"ang{k}",
            *[f"wdg{k}rate{i}" for i in range(1, 13)],
            f"cod{k}", f"cont{k}", f"node{k}",
            f"rma{k}", f"rmi{k}", f"vma{k}", f"vmi{k}",
            f"ntp{k}", f"tab{k}", f"cr{k}", f"cx{k}", f"cnxa{k}",
        ]

    net["transformer"] = {
        "fields": [
            "ibus", "jbus", "kbus", "ckt", "cw", "cz", "cm", "mag1", "mag2", "nmet", "name", "stat",
            "o1", "f1", "o2", "f2", "o3", "f3", "o4", "f4", "vecgrp", "zcod",
            "r1_2", "x1_2", "sbase1_2", "r2_3", "x2_3", "sbase2_3", "r3_1", "x3_1", "sbase3_1",
            "vmstar", "anstar",
            *_wdg_fields(1), *_wdg_fields(2), *_wdg_fields(3),
            "sav_trf_idx", "sav_tr3_idx", "sav_star_bus",
            "p_w1_mw", "q_w1_mvar", "s_w1_mva",
            "p_w2_mw", "q_w2_mvar", "s_w2_mva",
            "p_w3_mw", "q_w3_mvar", "s_w3_mva",
            "loading_w1_pct", "loading_w2_pct", "loading_w3_pct",
            "loading_max_pct", "p_loss_mw", "q_loss_mvar", "max_s_mva",
        ],
        "data": xf_rows,
    }

    # 19: area
    net["area"] = {
        "fields": [
            "iarea", "isw", "pdes", "ptol", "arname",
            "bus_count_nonstar", "p_gen_mw", "q_gen_mvar", "p_load_mw", "q_load_mvar", "q_fxsh_mvar", "q_swsh_mvar",
        ],
        "data": [
            [
                ar["id"], ar["isw"], _f32(ar["pdes_mw"]), _f32(ar["ptol_mw"]), _norm_str(ar["name"]),
                ar["bus_count_nonstar"],
                *[_r(v, 4) for v in area_agg.get(ar["id"], [0.0] * 6)],
            ]
            for ar in decoded["areas"]
        ],
    }

    # 20..27: DC / impedance / multi-section tables
    tdc2_fields = [
        "name", "mdc", "rdc", "setvl", "vschd", "vcmod", "rcomp", "delti", "met", "dcvmin", "cccitmx", "cccacc",
        "ipr", "nbr", "anmxr", "anmnr", "rcr", "xcr", "ebasr", "trr", "tapr", "tmxr", "tmnr", "stpr", "icr", "ndr", "ifr", "itr", "idr", "xcapr",
        "ipi", "nbi", "anmxi", "anmni", "rci", "xci", "ebasi", "tri", "tapi", "tmxi", "tmni", "stpi", "ici", "ndi", "ifi", "iti", "idi", "xcapi",
    ]
    tdc2_rows = []
    for d2 in decoded.get("twotermdc", []):
        row = []
        for col in tdc2_fields:
            val = d2.get(col)
            if isinstance(val, str):
                row.append(_norm_str(val))
            elif isinstance(val, float):
                row.append(_f32(val))
            else:
                row.append(val)
        tdc2_rows.append(row)
    net["twotermdc"] = {"fields": tdc2_fields, "data": tdc2_rows}

    vsc_fields = [
        "name", "mdc", "rdc", "o1", "f1", "o2", "f2", "o3", "f3", "o4", "f4",
        "ibus1", "type1", "mode1", "dcset1", "acset1", "aloss1", "bloss1", "minloss1", "smax1", "imax1", "pwf1", "maxq1", "minq1", "vsreg1", "nreg1", "rmpct1",
        "ibus2", "type2", "mode2", "dcset2", "acset2", "aloss2", "bloss2", "minloss2", "smax2", "imax2", "pwf2", "maxq2", "minq2", "vsreg2", "nreg2", "rmpct2",
    ]
    vsc_rows = []
    for vr in decoded.get("vscdc", []):
        row = []
        for col in vsc_fields:
            val = vr.get(col)
            if isinstance(val, str):
                row.append(_norm_str(val))
            elif isinstance(val, float):
                row.append(_f32(val))
            else:
                row.append(val)
        vsc_rows.append(row)
    net["vscdc"] = {"fields": vsc_fields, "data": vsc_rows}

    net["impcor"] = {
        "fields": ["itable", "tap", "refact", "imfact"],
        "data": [
            [im["itable"], _f32(im["tap"]), _f32(im["refact"]), _f32(im["imfact"])]
            for im in decoded.get("impcor", [])
        ],
    }
    net["ntermdc"] = {
        "fields": ["name", "nconv", "ndcbs", "ndcln", "mdc", "vconv", "vcmod", "vconvn"],
        "data": [
            [_norm_str(r[0]), r[1], r[2], r[3], r[4], r[5], _f32(r[6]), r[7]]
            for r in decoded.get("ntermdc", [])
        ],
    }
    net["ntermdcconv"] = {
        "fields": ["name", "ib", "nbrdg", "angmx", "angmn", "rc", "xc", "ebas", "tr", "tap", "tpmx", "tpmn", "tstp", "setvl", "dcpf", "marg", "cnvcod"],
        "data": [
            [
                _norm_str(r[0]), r[1], r[2],
                *[_f32(r[k]) for k in range(3, 16)],
                r[16],
            ]
            for r in decoded.get("ntermdcconv", [])
        ],
    }
    net["ntermdcbus"] = {
        "fields": ["name", "idc", "ib", "area", "zone", "dcname", "idc2", "rgrnd", "owner"],
        "data": [
            [_norm_str(r[0]), r[1], r[2], r[3], r[4], _norm_str(r[5]), r[6], _f32(r[7]), r[8]]
            for r in decoded.get("ntermdcbus", [])
        ],
    }
    net["ntermdclink"] = {
        "fields": ["name", "idc", "jdc", "dcckt", "met", "rdc", "ldc"],
        "data": [
            [_norm_str(r[0]), r[1], r[2], _norm_str(r[3]), r[4], _f32(r[5]), _f32(r[6])]
            for r in decoded.get("ntermdclink", [])
        ],
    }
    net["msline"] = {
        "fields": ["ibus", "jbus", "mslid", "met", *[f"dum{i}" for i in range(1, 10)]],
        "data": [
            [r[0], r[1], _norm_str(r[2]), r[3], *r[4:13]]
            for r in decoded.get("msline", [])
        ],
    }

    # 28..31: zone, iatrans, owner, facts
    net["zone"] = {
        "fields": [
            "izone", "zoname",
            "bus_count_nonstar", "p_gen_mw", "q_gen_mvar", "p_load_mw", "q_load_mvar", "q_fxsh_mvar", "q_swsh_mvar",
        ],
        "data": [
            [
                zn["id"], _norm_str(zn["name"]), zn["bus_count_nonstar"],
                *[_r(v, 4) for v in zone_agg.get(zn["id"], [0.0] * 6)],
            ]
            for zn in decoded["zones"]
        ],
    }
    net["iatrans"] = {
        "fields": ["arfrom", "arto", "trid", "ptran"],
        "data": [
            [r[0], r[1], _norm_str(r[2]), _f32(r[3])]
            for r in decoded.get("iatrans", [])
        ],
    }
    net["owner"] = {
        "fields": [
            "iowner", "owname",
            "bus_count_nonstar", "p_gen_mw", "q_gen_mvar", "p_load_mw", "q_load_mvar", "q_fxsh_mvar", "q_swsh_mvar",
        ],
        "data": [
            [
                ow["id"], _norm_str(ow["name"]), ow["bus_count_nonstar"],
                *[_r(v, 4) for v in owner_agg.get(ow["id"], [0.0] * 6)],
            ]
            for ow in decoded["owners"]
        ],
    }
    facts_fields = [
        "name", "ibus", "jbus", "mode", "pdes", "qdes", "vset", "shmx", "trmx", "vtmn", "vtmx",
        "vsmx", "imx", "linx", "rmpct", "owner", "set1", "set2", "vsref", "fcreg", "nreg", "mname",
    ]
    facts_rows = []
    for fc in decoded.get("facts", []):
        row = []
        for col in facts_fields:
            val = fc.get(col)
            if isinstance(val, str):
                row.append(_norm_str(val))
            elif isinstance(val, float):
                row.append(_f32(val))
            else:
                row.append(val)
        facts_rows.append(row)
    net["facts"] = {"fields": facts_fields, "data": facts_rows}

    # 32: swshunt
    sw_rows = []
    for sw in sorted(decoded["switched_shunts"], key=lambda x: (x["bus"], x.get("id", "1"))):
        swr = pf["swsh_results"][sw["index"]]
        blk_cols: list[Any] = []
        for k in range(8):
            if k < len(sw["blocks"]):
                blk_cols.extend([1, sw["blocks"][k]["steps"], _f32(sw["blocks"][k]["b_mvar"])])
            else:
                blk_cols.extend([None, None, None])
        sw_rows.append([
            sw["bus"], _norm_str(sw.get("id", "1")), sw["modsw"], sw["adjm"], sw["stat"],
            _f32(sw["vswhi"]), _f32(sw["vswlo"]), sw["swrem"], 0,
            _f32(sw["rmpct"]), _norm_str(sw["rmidnt"]), _f32(sw["binit_mvar"]), "",
            *blk_cols,
            sw["index"], sw["raw_flags"], _r(swr["q_actual_mvar"], 4),
            _f32(swr["b_min_mvar"]), _f32(swr["b_max_mvar"]),
        ])
    sw_blk_fields = [x for k in range(1, 9) for x in (f"s{k}", f"n{k}", f"b{k}")]
    net["swshunt"] = {
        "fields": [
            "ibus", "shntid", "modsw", "adjm", "stat", "vswhi", "vswlo", "swreg", "nreg",
            "rmpct", "rmidnt", "binit", "name", *sw_blk_fields,
            "sav_idx", "raw_flags", "q_actual_mvar", "b_min_mvar", "b_max_mvar",
        ],
        "data": sw_rows,
    }

    # 33..41: Remaining empty standard v36 tables
    net["gne"] = {
        "fields": [
            "name", "model", "nterm", "bus1", "bus2", "nreal", "nintg", "nchar", "stat", "owner", "nmet",
            *[f"real{i}" for i in range(1, 11)],
            *[f"intg{i}" for i in range(1, 11)],
            *[f"char{i}" for i in range(1, 11)],
        ],
        "data": [],
    }
    net["indmach"] = {
        "fields": [
            "ibus", "imid", "stat", "sc", "dc", "area", "zone", "owner", "name", "tc", "bc",
            "mbase", "ratekv", "pcode", "pset", "hconst", "aconst", "bconst", "dconst", "econst",
            "ra", "xa", "xm", "r1", "x1", "r2", "x2", "x3", "e1", "se1", "e2", "se2", "ia1", "ia2", "xamult",
        ],
        "data": [
            [
                *r[:8], _norm_str(r[8]), r[9], r[10],
                _f32(r[11]), _f32(r[12]), r[13],
                *[_f32(r[k]) for k in range(14, 35)],
            ]
            for r in decoded.get("indmach", [])
        ],
    }
    net["loadtype"] = {"fields": ["name", "desc"], "data": []}
    net["interface"] = {
        "fields": [
            "name", "inum", "type",
            *[f"ratmax{i}" for i in range(1, 13)],
            *[f"ratmin{i}" for i in range(1, 13)],
        ],
        "data": [],
    }
    net["itfelmt"] = {"fields": ["name", "type", "inum", "jnum", "knum", "namid", "dirctn", "imet", "weight"], "data": []}
    net["sysswd"] = {
        "fields": [
            "ibus", "jbus", "ckt", "xpu", *[f"rate{i}" for i in range(1, 13)],
            "stat", "nstat", "met", "stype", "name",
        ],
        "data": [
            [
                r[0], r[1], _norm_str(r[2]), _f32(r[3]),
                *[_f32(r[k]) for k in range(4, 16)],
                r[16], r[17], r[18], r[19], _norm_str(r[20]),
            ]
            for r in decoded.get("sysswd", [])
        ],
    }
    net["sub"] = {
        "fields": ["isub", "name", "lati", "long", "srg"],
        "data": [
            [r[0], _norm_str(r[1]), _f32(r[2]), _f32(r[3]), _f32(r[4])]
            for r in decoded.get("sub", [])
        ],
    }
    net["subnode"] = {
        "fields": ["isub", "inode", "name", "ibus", "stat", "vm", "va"],
        "data": [
            [r[0], r[1], _norm_str(r[2]), r[3], r[4], r[5], r[6]]
            for r in decoded.get("subnode", [])
        ],
    }
    subswd_rows = decoded.get("subswd", [])
    if subswd_rows and len(subswd_rows[0]) == 12:
        net["subswd"] = {
            "fields": ["isub", "inode", "jnode", "swdid", "name", "type", "stat", "nstat", "xpu", "rate1", "rate2", "rate3"],
            "data": [
                [
                    r[0], r[1], r[2], _norm_str(r[3]), _norm_str(r[4]),
                    r[5], r[6], r[7], _f32(r[8]), _f32(r[9]), _f32(r[10]), _f32(r[11]),
                ]
                for r in subswd_rows
            ],
        }
    else:
        net["subswd"] = {"fields": ["isub", "inode", "jnode", "swdid", "name", "type", "stat", "nstat", "xpu", "rsetnam"], "data": []}
    net["subterm"] = {
        "fields": ["isub", "inode", "type", "eqid", "ibus", "jbus", "kbus"],
        "data": decoded.get("subterm", []),
    }

    # 42..47: Additional .sav internal tables & solved result tables
    net["plant"] = {
        "fields": [
            "sav_plant_idx", "ibus", "name", "pg_mw", "qg_mvar",
            "qmax_mvar", "qmin_mvar", "vs_pu", "ireg", "rmpct",
            "gen_count", "active_gen_count",
        ],
        "data": [
            [
                pl["index"], pl["bus"], _norm_str(bus_by_num[pl["bus"]]["name"]),
                _r(pl["pg_mw"], 4), _r(pl["qg_mvar"], 4),
                _f32(pl["qmax_mvar"]), _f32(pl["qmin_mvar"]),
                _f32(pl["vs_pu"]), pl["ireg"], _f32(pl["rmpct"]),
                *gen_by_bus_cnt.get(pl["bus"], (0, 0)),
            ]
            for pl in sorted(decoded["plants"], key=lambda x: x["bus"])
        ],
    }

    tr3_by_star = {t3["star_bus"]: t3 for t3 in decoded["transformers_3w"]}
    star_rows = []
    for b in sorted((x for x in decoded["buses"] if x["is_star_bus"]), key=lambda x: x["num"]):
        t3 = tr3_by_star[b["num"]]
        dp, dq, _ = pf["bus_mismatch"][b["num"]]
        star_rows.append([
            b["index"], b["num"], _norm_str(b["name"]),
            t3["index"], t3["bus1"], t3["bus2"], t3["bus3"], _norm_str(t3["ckt"]), _norm_str(t3["name"]),
            b["vr_f64"], b["vi_f64"], _r(b["vm"], 6), _r(b["va_deg"], 5),
            _r(-dp, 6), _r(-dq, 6),
        ])
    net["tr3w_star_bus"] = {
        "fields": [
            "sav_bus_idx", "ibus", "name", "tr3_idx", "w1_bus", "w2_bus", "w3_bus", "ckt", "xfmr_name",
            "vr_f64", "vi_f64", "vm_pu", "va_deg", "p_net_mw", "q_net_mvar",
        ],
        "data": star_rows,
    }

    br_stat_map = {br["index"]: br["status"] for br in decoded["ac_branches"]}
    net["jumper"] = {
        "fields": ["sav_jmp_idx", "sav_br_idx", "ibus", "jbus", "ckt", "rep_bus", "stat", "p_mw", "q_mvar", "s_mva"],
        "data": [
            [
                j["jumper_index"], j["branch_index"], j["from_bus"], j["to_bus"],
                _norm_str(j["ckt"]), j["rep_bus"], br_stat_map.get(j["branch_index"], 1),
                _r(j["p_mw"], 4), _r(j["q_mvar"], 4), _r(math.hypot(j["p_mw"], j["q_mvar"]), 4),
            ]
            for j in decoded.get("jumpers", [])
        ],
    }

    net["branch_flow"] = {
        "fields": [
            "sav_br_idx", "elem_type", "ibus", "jbus", "kbus", "ckt", "name", "stat",
            "p_from_mw", "q_from_mvar", "s_from_mva",
            "p_to_mw", "q_to_mvar", "s_to_mva",
            "ratea_mva", "loading_pct", "p_loss_mw", "q_loss_mvar",
        ],
        "data": [
            [
                u["sav_br_idx"], u["elem_type"], u["ibus"], u["jbus"], u["kbus"], u["ckt"], u["name"], u["stat"],
                _r(u["p_from_mw"], 4), _r(u["q_from_mvar"], 4), _r(u["s_from_mva"], 4),
                _r(u["p_to_mw"], 4), _r(u["q_to_mvar"], 4), _r(u["s_to_mva"], 4),
                _f32(u["ratea_mva"]), _r(u["loading_pct"], 2), _r(u["p_loss_mw"], 5), _r(u["q_loss_mvar"], 5),
            ]
            for u in sorted(pf["unified_flows"], key=lambda x: x["sav_br_idx"])
        ],
    }

    mismatch_rows = []
    for b in sorted(decoded["buses"], key=lambda x: x["num"]):
        bn = b["num"]
        st = pf["bus_stats"][bn]
        dp, dq, ds = pf["bus_mismatch"][bn]
        mismatch_rows.append([
            bn, _norm_str(b["name"]), _f32(b["basekv"]), b["ide_sav"],
            _r(b["vm"], 6), _r(b["va_deg"], 5),
            _r(st["p_gen"], 4), _r(st["q_gen"], 4),
            _r(st["p_load"], 4), _r(st["q_load"], 4),
            _r(st["p_fxsh"], 4), _r(st["q_fxsh"], 4), _r(st["q_swsh"], 4),
            _r(st["p_flow"], 4), _r(st["q_flow"], 4),
            _r(dp, 5), _r(dq, 5), _r(ds, 5),
        ])
    net["bus_mismatch"] = {
        "fields": [
            "ibus", "name", "baskv", "ide_sav", "vm_pu", "va_deg",
            "p_gen_mw", "q_gen_mvar", "p_load_mw", "q_load_mvar",
            "p_fxsh_mw", "q_fxsh_mvar", "q_swsh_mvar",
            "p_flow_mw", "q_flow_mvar", "p_mismatch_mw", "q_mismatch_mvar", "s_mismatch_mva",
        ],
        "data": mismatch_rows,
    }

    tots = pf["totals"]
    max_mis = max(((pf["bus_mismatch"][b["num"]][2], b["num"]) for b in decoded["buses"]), default=(0.0, 0))
    swing_buses = [b for b in phys_buses if b["ide_raw"] == 3]
    summary_rows = [
        ["metadata", "sav_magic", meta["magic"], "-", "Binary header magic signature"],
        ["metadata", "sav_format_tag", meta["format_tag"], "-", "PSS/E version/format signature tag"],
        ["metadata", "sav_timestamp", meta["timestamp"].strip(), "-", "Saved case timestamp"],
        ["metadata", "sbase_mva", _f32(meta["sbase_mva"]), "MVA", "System base MVA"],
        ["metadata", "freqb_hz", _f32(meta["freqb_hz"]), "Hz", "Base frequency"],
        ["counts", "physical_buses", len(phys_buses), "count", "Non-star network buses"],
        ["counts", "star_buses", len(star_rows), "count", "Internal 3-winding transformer star buses"],
        ["counts", "total_sav_buses", len(decoded["buses"]), "count", "Total buses stored in .sav"],
        ["counts", "q_limited_pv_buses", sum(1 for b in phys_buses if b["ide_sav"] == -2), "count", "PV buses flagged as Q-limited (ide_sav == -2)"],
        ["counts", "plants", len(decoded["plants"]), "count", "Generator plant buses"],
        ["counts", "generators", len(decoded["generators"]), "count", "Total generators"],
        ["counts", "active_generators", sum(1 for g in decoded["generators"] if g["status"] == 1), "count", "In-service generators"],
        ["counts", "loads", len(decoded["loads"]), "count", "Total loads"],
        ["counts", "fixed_shunts", len(decoded["fixed_shunts"]), "count", "Fixed bus shunts"],
        ["counts", "switched_shunts", len(decoded["switched_shunts"]), "count", "Switched shunts"],
        ["counts", "ac_branches", len(decoded["ac_branches"]), "count", "AC lines and zero-impedance ties"],
        ["counts", "jumpers", len(decoded.get("jumpers", [])), "count", "Zero-impedance bus-tie branches with stored .sav flow"],
        ["counts", "transformers_2w", len(decoded["transformers_2w"]), "count", "2-winding transformers"],
        ["counts", "transformers_3w", len(decoded["transformers_3w"]), "count", "3-winding transformers"],
        ["totals", "total_generation_p", _r(tots["p_gen_mw"], 4), "MW", "Total active generation"],
        ["totals", "total_generation_q", _r(tots["q_gen_mvar"], 4), "MVAr", "Total reactive generation"],
        ["totals", "total_load_p", _r(tots["p_load_mw"], 4), "MW", "Total active load at solved voltages"],
        ["totals", "total_load_q", _r(tots["q_load_mvar"], 4), "MVAr", "Total reactive load at solved voltages"],
        ["totals", "total_fixed_shunt_p", _r(tots["p_fxsh_mw"], 4), "MW", "Fixed shunt real losses at solved voltages"],
        ["totals", "total_fixed_shunt_q", _r(tots["q_fxsh_mvar"], 4), "MVAr", "Fixed shunt reactive injection (+ = capacitive)"],
        ["totals", "total_switched_shunt_q", _r(tots["q_swsh_mvar"], 4), "MVAr", "Switched shunt reactive injection (+ = capacitive)"],
        ["totals", "ac_branch_losses_p", _r(tots["ac_loss_p_mw"], 4), "MW", "Total AC branch active power losses"],
        ["totals", "ac_branch_losses_q", _r(tots["ac_loss_q_mvar"], 4), "MVAr", "Total AC branch net reactive losses"],
        ["totals", "xfmr_2w_losses_p", _r(tots["xf2_loss_p_mw"], 4), "MW", "Total 2W transformer active power losses"],
        ["totals", "xfmr_2w_losses_q", _r(tots["xf2_loss_q_mvar"], 4), "MVAr", "Total 2W transformer reactive losses"],
        ["totals", "xfmr_3w_losses_p", _r(tots["xf3_loss_p_mw"], 4), "MW", "Total 3W transformer active power losses"],
        ["totals", "xfmr_3w_losses_q", _r(tots["xf3_loss_q_mvar"], 4), "MVAr", "Total 3W transformer reactive losses"],
        ["totals", "total_branch_losses_p", _r(tots["total_br_loss_p_mw"], 4), "MW", "Sum of AC, 2W, and 3W active power losses"],
        ["totals", "total_branch_losses_q", _r(tots["total_br_loss_q_mvar"], 4), "MVAr", "Sum of AC, 2W, and 3W reactive losses"],
        ["totals", "swing_bus_count", len(swing_buses), "count", "System swing (type 3) buses"],
        ["totals", "max_bus_mismatch_mva", _r(max_mis[0], 5), "MVA", f"Largest per-bus |dS| mismatch (bus {max_mis[1]})"],
    ]
    net["system_summary"] = {
        "fields": ["category", "metric", "value", "unit", "description"],
        "data": summary_rows,
    }

    return {
        "general": {"version": "36.5"},
        "network": net,
        "timeseries": {},
        "harmonics": {},
    }


def write_rawx_json(rawx_obj: dict[str, Any], out_path: Path, compact: bool = False) -> None:
    """Serialize .rawx using Kalam.rawx / bench.rawx formatting (row-per-line tables)."""
    if compact:
        out_path.write_text(json.dumps(rawx_obj, separators=(",", ":")), encoding="utf-8")
        return

    lines: list[str] = ["{"]
    lines.append(f'    "general":{json.dumps(rawx_obj["general"], separators=(",", ":"))}, ')
    lines.append('    "network":{')

    net_items = list(rawx_obj["network"].items())
    for t_idx, (t_name, tbl) in enumerate(net_items):
        t_comma = ", " if t_idx < len(net_items) - 1 else ""
        lines.append(f'        "{t_name}":{{')
        fields_str = ", ".join(json.dumps(f) for f in tbl["fields"])
        lines.append(f'            "fields":[{fields_str}], ')
        data = tbl["data"]
        if not data:
            lines.append('            "data":[]')
        elif not isinstance(data[0], list):
            row_str = ", ".join(json.dumps(x) for x in data)
            lines.append(f'            "data":[{row_str}]')
        else:
            lines.append('            "data":[')
            last_r = len(data) - 1
            for r_idx, row in enumerate(data):
                row_str = ", ".join(json.dumps(x) for x in row)
                r_comma = ", " if r_idx < last_r else ""
                lines.append(f'                [{row_str}]{r_comma}')
            lines.append('            ]')
        lines.append(f'        }}{t_comma}')

    lines.append('    }, ')
    lines.append(f'    "timeseries":{json.dumps(rawx_obj["timeseries"], separators=(",", ":"))}, ')
    lines.append(f'    "harmonics":{json.dumps(rawx_obj["harmonics"], separators=(",", ":"))}')
    lines.append("}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _clean_user_path(raw_input: str) -> Path:
    cleaned = raw_input.strip().strip('"').strip("'").strip()
    return Path(cleaned).expanduser()


def _prompt_paths_interactive() -> tuple[Path, Path]:
    print("=== PSS/E .sav to Extended .rawx Converter ===")
    while True:
        try:
            sav_str = input("Enter path to PSS/E .sav file or folder: ")
        except EOFError as exc:
            raise SystemExit("No input provided for .sav file path.") from exc
        in_path = _clean_user_path(sav_str)
        if in_path.is_file() or in_path.is_dir():
            break
        print(f"Path not found: {in_path}. Please try again.")

    if in_path.is_dir():
        default_out = in_path / "converted_rawx"
        try:
            out_str = input(f"Enter output folder [Enter for {default_out}]: ")
        except EOFError:
            out_str = ""
        out_path = _clean_user_path(out_str) if out_str.strip() else default_out
        return in_path, out_path

    default_out = in_path.with_suffix(".rawx")
    try:
        out_str = input(f"Enter output .rawx path [Enter for {default_out}]: ")
    except EOFError:
        out_str = ""
    out_path = _clean_user_path(out_str) if out_str.strip() else default_out
    if out_path.suffix.lower() != ".rawx":
        out_path = out_path.with_suffix(".rawx")
    return in_path, out_path


def _convert_single_file(sav_path: Path, out_path: Path, compact: bool = False) -> dict[str, Any]:
    decoded = decode_sav(sav_path)
    rawx_obj = build_rawx_from_sav(decoded)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    write_rawx_json(rawx_obj, out_path, compact=compact)
    return rawx_obj


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert a PSS/E .sav binary saved case (v32 or v33-v36) or folder into extended PSS/E v36 .rawx format."
    )
    parser.add_argument("sav", nargs="?", type=Path, help="Input .sav file or folder (prompts interactively if omitted)")
    parser.add_argument("-o", "--out", type=Path, help="Output .rawx file or folder path (defaults to <sav_stem>.rawx or <dir>/converted_rawx)")
    parser.add_argument("--compact", action="store_true", help="Write minified single-line JSON instead of formatted .rawx")
    args = parser.parse_args()

    if args.sav is None:
        in_path, out_path = _prompt_paths_interactive()
    else:
        in_path = args.sav.expanduser()
        if not in_path.exists():
            raise SystemExit(f"Input .sav file or folder not found: {in_path}")
        if in_path.is_dir():
            out_path = args.out.expanduser() if args.out else (in_path / "converted_rawx")
        else:
            out_path = args.out.expanduser() if args.out else in_path.with_suffix(".rawx")

    if in_path.is_dir():
        sav_files = sorted(in_path.glob("*.sav"))
        if not sav_files:
            raise SystemExit(f"No .sav files found in folder: {in_path}")
        out_path.mkdir(parents=True, exist_ok=True)
        print(f"Batch converting {len(sav_files)} .sav files from {in_path} -> {out_path}")
        ok_cnt = 0
        for sp in sav_files:
            dest = out_path / f"{sp.stem}.rawx"
            try:
                rawx_obj = _convert_single_file(sp, dest, compact=args.compact)
                net = rawx_obj["network"]
                ok_cnt += 1
                print(
                    f"  [OK] {sp.name} -> {dest.name} ({dest.stat().st_size:,} B) | "
                    f"Buses={len(net['bus']['data'])}, AC={len(net['acline']['data'])}, "
                    f"Xfmr={len(net['transformer']['data'])}"
                )
            except Exception as exc:
                print(f"  [FAIL] {sp.name}: {exc}")
        print(f"Completed: {ok_cnt}/{len(sav_files)} converted.")
        if ok_cnt != len(sav_files):
            raise SystemExit(1)
        return

    try:
        rawx_obj = _convert_single_file(in_path, out_path, compact=args.compact)
    except Exception as exc:
        msg = str(exc)
        if "Supported PSS/E .sav versions" not in msg:
            msg = f"{msg}. Please check the .sav file version. {SUPPORTED_VERSIONS_MSG}"
        raise SystemExit(f"Error converting '{in_path.name}': {msg}") from None
    net = rawx_obj["network"]
    summary = {row[1]: (row[2], row[3]) for row in net["system_summary"]["data"]}
    print(f"Converted: {in_path}")
    print(f"Generated: {out_path} ({out_path.stat().st_size:,} bytes)")
    print(
        f"  Buses={len(net['bus']['data'])} (+{len(net['tr3w_star_bus']['data'])} star), "
        f"Loads={len(net['load']['data'])}, FxSh={len(net['fixshunt']['data'])}, "
        f"Gens={len(net['generator']['data'])}, AC={len(net['acline']['data'])}, "
        f"Xfmr={len(net['transformer']['data'])}, SwSh={len(net['swshunt']['data'])}"
    )
    print(
        f"  Gen={summary['total_generation_p'][0]} MW / {summary['total_generation_q'][0]} MVAr | "
        f"Load={summary['total_load_p'][0]} MW / {summary['total_load_q'][0]} MVAr | "
        f"BrLoss={summary['total_branch_losses_p'][0]} MW | "
        f"Jumpers={len(net['jumper']['data'])}"
    )


if __name__ == "__main__":
    main()
