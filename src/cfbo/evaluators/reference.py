"""Optimum referensi analytical_v2 lewat pencarian menyeluruh tervektorisasi (brief §8 M3).

Menghitung EDP minimum atas SELURUH ruang desain (±1–2 miliar titik) tanpa mengevaluasi
titik satu per satu: kendala dan metrik dihitung dengan numpy per chunk.

Struktur pencarian (hasilnya sama persis dengan enumerasi penuh lewat evaluator utama; ini
diuji pada ruang kecil):
  - semua kombinasi tile (pasangan M x N x K) dibentuk satu kali sebagai array datar;
  - kendala L1 hanya bergantung pada (tile, b_l1) dan L2 pada (tile, b_l2), sehingga mask
    tile valid disiapkan per b_l1 dan per b_l2; PE dan area hanya bergantung pada
    (px,py,b_l1,b_l2) dan diperiksa per kombinasi perangkat keras (memakai ConstraintChecker);
  - DRAM_B hanya bergantung pada (tile, loop_order); SRAM_B pada (tile, loop_order, px, py).

Kernel yang sama (`refetch_factors_vec`, `dram_bytes_vec`, `sram_bytes_vec`, ...) dipakai oleh
`metrics_vec_for_configs` untuk verifikasi terhadap evaluator skalar.

Modul murni: tanpa I/O (kecuali jam yang dapat disuntik dan callback `progress`).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import ArchSpec, DesignConfig, Workload
from cfbo.evaluators.analytical import IRRELEVANT_DIM, AnalyticalEvaluator, compute_metrics
from cfbo.space import DesignSpace

Arr = np.ndarray


# ---------------------------------------------------------------------- kernel vektor
def refetch_factors_vec(order: str, n_m: Any, n_n: Any, n_k: Any) -> tuple[Arr, Arr, Arr]:
    """(f_A, f_B, f_C) vektor untuk loop_order tunggal `order`; count boleh array atau skalar."""
    counts = {"M": n_m, "N": n_n, "K": n_k}
    shape = np.broadcast(n_m, n_n, n_k).shape
    out: list[Arr] = []
    for tensor in ("A", "B", "C"):
        r = IRRELEVANT_DIM[tensor]
        cond = np.zeros(shape, dtype=bool)
        for d in order[order.index(r) + 1 :]:
            cond = cond | (np.asarray(counts[d]) > 1)
        out.append(np.where(cond, counts[r], 1).astype(np.int64))
    return out[0], out[1], out[2]


def dram_bytes_vec(
    workload: Workload, arch: ArchSpec, order: str, n_m: Any, n_n: Any, n_k: Any
) -> Arr:
    pr, w = arch.precision_bytes, workload
    fa, fb, fc = refetch_factors_vec(order, n_m, n_n, n_k)
    return (
        w.M * w.K * pr.input * fa
        + w.K * w.N * pr.weight * fb
        + pr.output * w.M * w.N * (2 * fc - 1)
    )


def sram_bytes_vec(
    arch: ArchSpec, order: str, tm: Any, tn: Any, tk: Any,
    n_m: Any, n_n: Any, n_k: Any, c_m: Any, c_n: Any, c_k: Any,
) -> Arr:  # fmt: skip
    pr = arch.precision_bytes
    fa, fb, fc = refetch_factors_vec(order, c_m, c_n, c_k)
    n_tiles = n_m * n_n * n_k
    return n_tiles * (
        tm * tk * pr.input * fa + tk * tn * pr.weight * fb + pr.output * tm * tn * (2 * fc - 1)
    )


def compute_cycles_vec(
    n_m: Any, n_n: Any, n_k: Any, c_m: Any, c_n: Any, c_k: Any,
    tm1: Any, tn1: Any, tk1: Any,
) -> Arr:  # fmt: skip
    return n_m * n_n * n_k * c_m * c_n * c_k * tm1 * tn1 * tk1


def energy_latency_vec(
    arch: ArchSpec, macs: int, dram: Arr, sram: Arr, compute: Arr, b_l1: Any, b_l2: Any
) -> tuple[Arr, Arr]:
    """(E_pJ, latency_cycles) dari bagian-bagian metrik (rumus brief §5)."""
    an = arch.analytical
    energy = (
        an.dram_pj_per_byte * dram
        + an.sram_pj_per_byte_ref * np.sqrt(b_l2 / an.sram_ref_kb) * sram
        + an.rf_pj_per_access_ref * np.sqrt(b_l1 / an.rf_ref_bytes) * an.rf_accesses_per_mac * macs
        + an.mac_pj * macs
    )
    latency = np.maximum(
        np.maximum(compute.astype(np.float64), sram / an.sram_bytes_per_cycle),
        dram / an.dram_bytes_per_cycle,
    )
    return energy, latency


def metrics_vec_for_configs(
    workload: Workload, arch: ArchSpec, cfgs: Sequence[DesignConfig]
) -> dict[str, Arr]:
    """Metrik vektor untuk config arbitrer (faktor-konsisten): kunci dram, sram, compute,
    energy_pj, latency. Dikelompokkan per loop_order lalu memakai kernel yang sama dengan
    pencarian menyeluruh."""
    n = len(cfgs)
    keys = ("dram", "sram", "compute", "energy_pj", "latency")
    out = {k: np.zeros(n, dtype=np.float64) for k in keys}
    if n == 0:
        return out
    col = {
        name: np.array([getattr(c, name) for c in cfgs], dtype=np.int64)
        for name in ("tm1", "tn1", "tk1", "tm2", "tn2", "tk2", "px", "py", "b_l1", "b_l2")
    }
    orders = np.array([c.loop_order for c in cfgs])
    tm, tn, tk = col["tm1"] * col["tm2"], col["tn1"] * col["tn2"], col["tk1"] * col["tk2"]
    if np.any(workload.M % tm) or np.any(workload.N % tn) or np.any(workload.K % tk):
        raise ValueError("ada config dengan tile yang tidak membagi dimensi workload")
    n_m, n_n, n_k = workload.M // tm, workload.N // tn, workload.K // tk
    ux, uy = np.minimum(col["px"], col["tm2"]), np.minimum(col["py"], col["tn2"])
    c_m, c_n, c_k = -(-col["tm2"] // ux), -(-col["tn2"] // uy), col["tk2"]
    macs = workload.M * workload.N * workload.K
    for order in np.unique(orders):
        i = np.flatnonzero(orders == order)
        dram = dram_bytes_vec(workload, arch, str(order), n_m[i], n_n[i], n_k[i])
        sram = sram_bytes_vec(
            arch, str(order), tm[i], tn[i], tk[i], n_m[i], n_n[i], n_k[i], c_m[i], c_n[i], c_k[i]
        )
        comp = compute_cycles_vec(
            n_m[i], n_n[i], n_k[i], c_m[i], c_n[i], c_k[i],
            col["tm1"][i], col["tn1"][i], col["tk1"][i],
        )  # fmt: skip
        energy, latency = energy_latency_vec(
            arch, macs, dram, sram, comp, col["b_l1"][i], col["b_l2"][i]
        )
        out["dram"][i], out["sram"][i], out["compute"][i] = dram, sram, comp
        out["energy_pj"][i], out["latency"][i] = energy, latency
    return out


# ---------------------------------------------------------------------- hasil pencarian
@dataclass(frozen=True)
class OptimumResult:
    workload_id: str
    config: DesignConfig
    edp: float  # dari evaluator utama (skalar)
    edp_vector: float  # dari kernel vektor pencarian
    energy_uj: float
    latency_cycles: float
    area_mm2: float
    n_valid: int  # jumlah titik valid di seluruh ruang
    size: int  # ukuran ruang
    n_at_optimum: int  # titik dengan EDP persis sama dengan optimum (kesamaan float eksak)
    wall_time_s: float
    label: str  # "exact": pencarian menyeluruh tanpa pemangkasan heuristik


def find_optimum(
    workload: Workload,
    arch: ArchSpec,
    *,
    chunk_size: int = 1 << 20,
    progress: Callable[[str], None] | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> OptimumResult:
    """EDP minimum eksak atas seluruh ruang desain valid (keseluruhan tervektorisasi)."""
    if chunk_size < 1:
        raise ValueError("chunk_size harus >= 1")
    t_start = clock()
    space = DesignSpace(workload, arch)
    checker = ConstraintChecker(workload, arch)
    w, pr = workload, arch.precision_bytes

    pairs = {d: np.array(space.pairs(d), dtype=np.int64) for d in ("M", "N", "K")}  # type: ignore[arg-type]
    p_m, p_n, p_k = len(pairs["M"]), len(pairs["N"]), len(pairs["K"])
    # indeks datar tile = (iM * p_n + iN) * p_k + iK
    tm1 = np.repeat(pairs["M"][:, 0], p_n * p_k)
    tm2 = np.repeat(pairs["M"][:, 1], p_n * p_k)
    tn1 = np.tile(np.repeat(pairs["N"][:, 0], p_k), p_m)
    tn2 = np.tile(np.repeat(pairs["N"][:, 1], p_k), p_m)
    tk1 = np.tile(pairs["K"][:, 0], p_m * p_n)
    tk2 = np.tile(pairs["K"][:, 1], p_m * p_n)
    t_m, t_n, t_k = tm1 * tm2, tn1 * tn2, tk1 * tk2
    n_m, n_n, n_k = w.M // t_m, w.N // t_n, w.K // t_k
    l1_need = tm1 * tk1 * pr.input + tk1 * tn1 * pr.weight + tm1 * tn1 * pr.output
    l2_need = t_m * t_k * pr.input + t_k * t_n * pr.weight + t_m * t_n * pr.output
    base = {
        "tm1": tm1, "tn1": tn1, "tk1": tk1, "tm2": tm2, "tn2": tn2, "tk2": tk2,
        "t_m": t_m, "t_n": t_n, "t_k": t_k, "n_m": n_m, "n_n": n_n, "n_k": n_k,
    }  # fmt: skip
    macs = w.M * w.N * w.K

    def hardware_ok(px: int, py: int, b1: int, b2: int) -> bool:
        """PE dan area: dinilai oleh ConstraintChecker (area tak bergantung pada tile)."""
        if px * py > arch.pe_max:
            return False
        probe = DesignConfig(
            tm1=1, tn1=1, tk1=1, tm2=1, tn2=1, tk2=1,
            loop_order=arch.loop_orders[0], px=px, py=py, b_l1=b1, b_l2=b2,
        )  # fmt: skip
        return checker.area_mm2(probe) <= arch.area.a_max_mm2

    best_edp = math.inf
    best_key: tuple[int, str, int, int, int, int] | None = None
    n_at = 0
    n_valid = 0
    combos = [(b1, b2) for b1 in arch.b_l1_options for b2 in arch.b_l2_options]
    for done, (b1, b2) in enumerate(combos, start=1):
        pes = [(px, py) for px, py in space_pe(arch) if hardware_ok(px, py, b1, b2)]
        if pes:
            sel = np.flatnonzero((l1_need <= b1) & (l2_need <= b2 * 1024))
            for start in range(0, sel.size, chunk_size):
                s = sel[start : start + chunk_size]
                g = {k: v[s] for k, v in base.items()}
                dram = {
                    lo: dram_bytes_vec(w, arch, lo, g["n_m"], g["n_n"], g["n_k"])
                    for lo in arch.loop_orders
                }
                for px, py in pes:
                    ux, uy = np.minimum(px, g["tm2"]), np.minimum(py, g["tn2"])
                    c_m, c_n, c_k = -(-g["tm2"] // ux), -(-g["tn2"] // uy), g["tk2"]
                    comp = compute_cycles_vec(
                        g["n_m"], g["n_n"], g["n_k"], c_m, c_n, c_k, g["tm1"], g["tn1"], g["tk1"]
                    )
                    for lo in arch.loop_orders:
                        sram = sram_bytes_vec(
                            arch, lo, g["t_m"], g["t_n"], g["t_k"],
                            g["n_m"], g["n_n"], g["n_k"], c_m, c_n, c_k,
                        )  # fmt: skip
                        energy, latency = energy_latency_vec(
                            arch, macs, dram[lo], sram, comp, b1, b2
                        )
                        edp = energy / 1e6 * latency
                        n_valid += s.size
                        j = int(np.argmin(edp))
                        m = float(edp[j])
                        if m < best_edp:
                            best_edp = m
                            best_key = (int(s[j]), lo, px, py, b1, b2)
                            n_at = int(np.count_nonzero(edp == m))
                        elif m == best_edp:
                            n_at += int(np.count_nonzero(edp == m))
        if progress is not None:
            best_txt = f"{math.log10(best_edp):.4f}" if best_key else "-"
            progress(
                f"[{done}/{len(combos)}] b_l1={b1} b_l2={b2}: valid kumulatif {n_valid:,}; "
                f"log10(EDP) terbaik {best_txt}"
            )
    if best_key is None:
        raise ValueError("tidak ada config valid di ruang ini")

    flat, lo, px, py, b1, b2 = best_key
    i_m, rem = divmod(flat, p_n * p_k)
    i_n, i_k = divmod(rem, p_k)
    cfg = DesignConfig(
        tm1=int(pairs["M"][i_m, 0]), tm2=int(pairs["M"][i_m, 1]),
        tn1=int(pairs["N"][i_n, 0]), tn2=int(pairs["N"][i_n, 1]),
        tk1=int(pairs["K"][i_k, 0]), tk2=int(pairs["K"][i_k, 1]),
        loop_order=lo, px=px, py=py, b_l1=b1, b_l2=b2,
    )  # type: ignore[arg-type]  # fmt: skip
    # Optimum dilaporkan lewat evaluator utama (skalar), bukan dari kernel vektor.
    r = AnalyticalEvaluator(workload, arch, clock=lambda: 0.0).evaluate(cfg)
    if not r.valid or r.edp is None or r.energy_uj is None or r.latency_cycles is None:
        raise RuntimeError(f"optimum bukan valid menurut evaluator utama: {cfg.to_json()}")
    assert r.area_mm2 is not None
    return OptimumResult(
        workload_id=workload.id,
        config=cfg,
        edp=r.edp,
        edp_vector=best_edp,
        energy_uj=r.energy_uj,
        latency_cycles=r.latency_cycles,
        area_mm2=r.area_mm2,
        n_valid=n_valid,
        size=space.size(),
        n_at_optimum=n_at,
        wall_time_s=clock() - t_start,
        label="exact",
    )


def space_pe(arch: ArchSpec) -> list[tuple[int, int]]:
    return [(int(p[0]), int(p[1])) for p in arch.pe_array_options]


# --------------------------------------------------------------------------- verifikasi
@dataclass(frozen=True)
class VerificationReport:
    ok: bool
    optimum_rel_error: float  # |EDP evaluator - EDP kernel vektor| / EDP evaluator
    vector_vs_scalar_max_rel_error: float  # kernel vektor vs evaluator skalar, config acak
    n_random: int
    n_sampled_valid: int
    n_sampled_better_than_optimum: int  # harus 0


REL_TOL = 1e-9


def verify_optimum(
    workload: Workload,
    arch: ArchSpec,
    result: OptimumResult,
    *,
    n_random: int = 1000,
    seed: int = 0,
) -> VerificationReport:
    """Verifikasi: (1) optimum lewat evaluator utama cocok dengan kernel vektor, (2) kernel
    vektor cocok dengan evaluator skalar pada n_random config acak (galat relatif < 1e-9),
    (3) tak ada config acak valid yang mengalahkan optimum."""
    space = DesignSpace(workload, arch)
    n = min(n_random, space.size())
    cfgs = space.candidates(n, np.random.default_rng(seed))
    vec = metrics_vec_for_configs(workload, arch, cfgs)
    worst = 0.0
    for i, c in enumerate(cfgs):
        m = compute_metrics(workload, arch, c)
        for got, want in (
            (vec["dram"][i], m.dram_bytes),
            (vec["sram"][i], m.sram_bytes),
            (vec["compute"][i], m.compute_cycles),
            (vec["energy_pj"][i], m.energy_pj),
            (vec["latency"][i], m.latency_cycles),
        ):
            worst = max(worst, abs(got - want) / abs(want))
    ev = AnalyticalEvaluator(workload, arch, clock=lambda: 0.0)
    n_valid = n_better = 0
    for c in cfgs:
        r = ev.evaluate(c)
        if r.valid and r.edp is not None:
            n_valid += 1
            if r.edp < result.edp * (1 - 1e-12):
                n_better += 1
    opt_err = abs(result.edp - result.edp_vector) / result.edp
    return VerificationReport(
        ok=bool(opt_err < REL_TOL and worst < REL_TOL and n_better == 0),
        optimum_rel_error=opt_err,
        vector_vs_scalar_max_rel_error=worst,
        n_random=n,
        n_sampled_valid=n_valid,
        n_sampled_better_than_optimum=n_better,
    )


# ------------------------------------------------------------------------ rekaman JSON
def optimum_record(
    result: OptimumResult, workload: Workload, arch: ArchSpec, report: VerificationReport
) -> dict[str, Any]:
    """Rekaman JSON-serialisable untuk results/reference_optimum.json (satu workload)."""
    arch_json = json.dumps(arch.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
    return {
        "workload": workload.id,
        "M": workload.M,
        "N": workload.N,
        "K": workload.K,
        "backend": "analytical_v2",
        "label": result.label,
        "edp": result.edp,
        "log10_edp": math.log10(result.edp),
        "config": result.config.model_dump(),
        "energy_uj": result.energy_uj,
        "latency_cycles": result.latency_cycles,
        "area_mm2": result.area_mm2,
        "n_valid": result.n_valid,
        "size": result.size,
        "vmr_exact": result.n_valid / result.size,
        "n_at_optimum": result.n_at_optimum,
        "arch_sha256": hashlib.sha256(arch_json.encode("utf-8")).hexdigest(),
        "wall_time_s": result.wall_time_s,
        "verification": asdict(report),
    }
