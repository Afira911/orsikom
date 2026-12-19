"""Model analytical_v2 (brief §5). Milik Orang 1.

Rumus dan koefisien mengikuti brief §5; semua koefisien dibaca dari ArchSpec
(configs/arch.yaml), tidak ada angka tersembunyi di sini.

CATATAN KETERBATASAN: koefisien energi/bandwidth adalah ASUMSI MODEL dari brief, bukan hasil
pengukuran atau angka bersumber yang telah diverifikasi. Naskah harus menyebutnya sebagai
asumsi model analitik (atau menambahkan sumber) dan tidak menyebut hasilnya Timeloop.

Notasi: n_d = D/(t_d1*t_d2) tile L2 per dimensi; ux=min(px,tm2), uy=min(py,tn2);
c_M=ceil(tm2/ux), c_N=ceil(tn2/uy), c_K=tk2. Tensor A=(M,K), B=(K,N), C=(M,N); dimensi tak
relevan A:N, B:M, C:K. Faktor muat-ulang f_X = count_r bila ada loop di dalam r (menurut
loop_order, luar -> dalam) dengan count>1, selain itu 1.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from cfbo.contracts import ArchSpec, DesignConfig, Workload
from cfbo.evaluators.base import CheckedEvaluator, Ppa

Bound = Literal["compute", "sram", "dram"]

# Dimensi yang tak relevan bagi tiap tensor (A=(M,K), B=(K,N), C=(M,N)).
IRRELEVANT_DIM: dict[str, str] = {"A": "N", "B": "M", "C": "K"}


def refetch_factors(order: str, counts: Mapping[str, int]) -> tuple[int, int, int]:
    """(f_A, f_B, f_C) untuk loop_order `order` (luar -> dalam) dan count tiap dimensi."""

    def factor(r: str) -> int:
        inner = order[order.index(r) + 1 :]
        return counts[r] if any(counts[d] > 1 for d in inner) else 1

    return factor(IRRELEVANT_DIM["A"]), factor(IRRELEVANT_DIM["B"]), factor(IRRELEVANT_DIM["C"])


@dataclass(frozen=True)
class AnalyticalMetrics:
    dram_bytes: int
    sram_bytes: int
    macs: int
    energy_pj: float
    compute_cycles: int
    latency_cycles: float
    bound: Bound  # suku mana yang menentukan latensi; seri -> compute, lalu sram, lalu dram


def compute_metrics(workload: Workload, arch: ArchSpec, cfg: DesignConfig) -> AnalyticalMetrics:
    """Metrik model untuk satu config faktor-konsisten (tile L2 membagi tiap dimensi).

    Tidak memeriksa kendala memori/area/PE (itu tugas ConstraintChecker); gagal keras bila
    tile tidak membagi dimensi karena n_d tidak terdefinisi.
    """
    w, pr, an = workload, arch.precision_bytes, arch.analytical
    tm, tn, tk = cfg.tm1 * cfg.tm2, cfg.tn1 * cfg.tn2, cfg.tk1 * cfg.tk2
    if w.M % tm or w.N % tn or w.K % tk:
        raise ValueError(f"tile L2 ({tm},{tn},{tk}) tidak membagi ({w.M},{w.N},{w.K})")
    n = {"M": w.M // tm, "N": w.N // tn, "K": w.K // tk}

    ux, uy = min(cfg.px, cfg.tm2), min(cfg.py, cfg.tn2)
    c = {"M": -(-cfg.tm2 // ux), "N": -(-cfg.tn2 // uy), "K": cfg.tk2}

    fa_n, fb_n, fc_n = refetch_factors(cfg.loop_order, n)
    dram = (
        w.M * w.K * pr.input * fa_n
        + w.K * w.N * pr.weight * fb_n
        + pr.output * w.M * w.N * (2 * fc_n - 1)
    )

    fa_c, fb_c, fc_c = refetch_factors(cfg.loop_order, c)
    n_tiles = n["M"] * n["N"] * n["K"]
    sram = n_tiles * (
        tm * tk * pr.input * fa_c
        + tk * tn * pr.weight * fb_c
        + pr.output * tm * tn * (2 * fc_c - 1)
    )

    macs = w.M * w.N * w.K
    energy_pj = (
        an.dram_pj_per_byte * dram
        + an.sram_pj_per_byte_ref * math.sqrt(cfg.b_l2 / an.sram_ref_kb) * sram
        + an.rf_pj_per_access_ref
        * math.sqrt(cfg.b_l1 / an.rf_ref_bytes)
        * an.rf_accesses_per_mac
        * macs
        + an.mac_pj * macs
    )

    compute = n_tiles * c["M"] * c["N"] * c["K"] * cfg.tm1 * cfg.tn1 * cfg.tk1
    terms = (
        ("compute", float(compute)),
        ("sram", sram / an.sram_bytes_per_cycle),
        ("dram", dram / an.dram_bytes_per_cycle),
    )
    bound, latency = max(terms, key=lambda t: t[1])  # max() memilih yang pertama bila seri
    return AnalyticalMetrics(
        dram_bytes=dram,
        sram_bytes=sram,
        macs=macs,
        energy_pj=energy_pj,
        compute_cycles=compute,
        latency_cycles=latency,
        bound=bound,  # type: ignore[arg-type]
    )


class AnalyticalEvaluator(CheckedEvaluator):
    """Backend analitik. Konstruktor: `AnalyticalEvaluator(workload, arch)` (antarmuka M5)."""

    name = "analytical_v2"
    version = "brief-3.0"  # versi rumus: brief §5 v3.0

    def _ppa(self, cfg: DesignConfig) -> Ppa:
        m = compute_metrics(self.workload, self.arch, cfg)
        return Ppa(energy_uj=m.energy_pj / 1e6, latency_cycles=m.latency_cycles)
