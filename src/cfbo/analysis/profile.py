"""Profil ruang desain (brief §5, §8 M3). Milik Orang 1.

Modul murni (tanpa I/O): sampel acak dari DesignSpace, dinilai dengan ConstraintChecker dan
model analytical_v2. Pembanding adalah angka "pengujian awal" di brief §5; deviasi lebih dari
2 poin persen DILAPORKAN, koefisien tidak disetel.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

import numpy as np

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import ArchSpec, Workload
from cfbo.evaluators.analytical import compute_metrics
from cfbo.space import DesignSpace

CODES: tuple[str, ...] = (
    "FACTOR_DIVISIBILITY_ERROR",
    "PE_ARRAY_EXCEEDED",
    "L1_RF_OVERFLOW",
    "L2_SRAM_OVERFLOW",
    "AREA_BUDGET_EXCEEDED",
)

# Angka pembanding dari brief §5 (pengujian awal 40.000 sampel acak/workload).
BRIEF_REFERENCE: dict[str, dict[str, float]] = {
    "resnet50_conv3x": {"vmr": 0.25, "area_active": 0.19},
    "bert_ffn": {"vmr": 0.16, "area_active": 0.19},
}
BRIEF_LOOP_ORDER_MIN = 0.99  # ">99% kandidat valid" berubah EDP-nya oleh loop_order
TOLERANCE = 0.02  # 2 poin persen


def _edp(workload: Workload, arch: ArchSpec, cfg: Any) -> float:
    m = compute_metrics(workload, arch, cfg)
    return m.energy_pj / 1e6 * m.latency_cycles


def profile_workload(workload: Workload, arch: ArchSpec, n: int, seed: int) -> dict[str, Any]:
    """Profil dari n sampel acak (seragam per dimensi) untuk satu workload."""
    space = DesignSpace(workload, arch)
    checker = ConstraintChecker(workload, arch)
    rng = np.random.default_rng(seed)

    code_counts: Counter[str] = Counter()
    bound_counts: Counter[str] = Counter()
    log_edps: list[float] = []
    n_valid = 0
    n_loop_changes = 0
    for _ in range(n):
        cfg = space.sample(rng)
        diagnostics = checker.check(cfg)
        for code in {d.code for d in diagnostics}:
            code_counts[code] += 1
        if diagnostics:
            continue
        n_valid += 1
        m = compute_metrics(workload, arch, cfg)
        bound_counts[m.bound] += 1
        edp = m.energy_pj / 1e6 * m.latency_cycles
        log_edps.append(math.log10(edp))
        # loop_order tidak memengaruhi validitas, jadi semua variannya valid dan dapat dibandingkan
        variants = [_edp(workload, arch, cfg.model_copy(update={"loop_order": lo}))
                    for lo in arch.loop_orders]  # fmt: skip
        if max(variants) - min(variants) > 1e-12 * max(variants):
            n_loop_changes += 1

    code_freq = {c: code_counts[c] / n for c in CODES}
    if n_valid:
        q = np.percentile(log_edps, [0, 25, 50, 75, 100])
        log10_edp: dict[str, float] | None = {
            k: float(v) for k, v in zip(("min", "p25", "median", "p75", "max"), q, strict=True)
        }
        bound_share: dict[str, float] | None = {
            b: bound_counts[b] / n_valid for b in ("compute", "sram", "dram")
        }
        loop_changes: float | None = n_loop_changes / n_valid
    else:
        log10_edp, bound_share, loop_changes = None, None, None
    return {
        "workload": workload.id,
        "n": n,
        "seed": seed,
        "n_valid": n_valid,
        "vmr": n_valid / n,
        "code_freq": code_freq,
        "area_active": code_freq["AREA_BUDGET_EXCEEDED"],
        "bound_share": bound_share,
        "log10_edp": log10_edp,
        "loop_order_changes_edp": loop_changes,
    }


def deviations_from_brief(profile: dict[str, Any]) -> list[str]:
    """Catatan untuk tiap besaran yang menyimpang >2 poin persen dari brief §5 (kosong = cocok)."""
    ref = BRIEF_REFERENCE.get(profile["workload"])
    if ref is None:
        return []
    notes: list[str] = []
    for key, label in (("vmr", "vmr"), ("area_active", "batas area aktif (area)")):
        got = profile[key]
        if abs(got - ref[key]) > TOLERANCE:
            notes.append(
                f"{label}: terukur {got:.4f} vs brief ≈{ref[key]:.2f} "
                f"(selisih {abs(got - ref[key]) * 100:.1f} poin persen > 2)"
            )
    loop = profile["loop_order_changes_edp"]
    if loop is not None and loop < BRIEF_LOOP_ORDER_MIN - TOLERANCE:
        notes.append(
            f"loop_order mengubah EDP pada {loop:.4f} kandidat valid "
            f"vs brief >{BRIEF_LOOP_ORDER_MIN}"
        )
    return notes


def format_profile(profile: dict[str, Any]) -> str:
    """Ringkasan teks profil untuk dibaca manusia."""
    p = profile
    lines = [
        f"Workload {p['workload']}  (n={p['n']}, seed={p['seed']})",
        f"  VMR = {p['vmr']:.4f}  ({p['n_valid']} valid)",
        "  Frekuensi pelanggaran (porsi sampel; dapat tumpang tindih):",
    ]
    lines += [f"    {code:<28}{p['code_freq'][code]:.4f}" for code in CODES]
    if p["n_valid"]:
        b, q = p["bound_share"], p["log10_edp"]
        lines += [
            "  Porsi bound (di antara yang valid): "
            f"compute {b['compute']:.4f} · SRAM {b['sram']:.4f} · DRAM {b['dram']:.4f}",
            f"  log10(EDP) valid: min {q['min']:.3f} · p25 {q['p25']:.3f}"
            f" · median {q['median']:.3f} · p75 {q['p75']:.3f} · maks {q['max']:.3f}",
            f"  loop_order mengubah EDP pada {p['loop_order_changes_edp']:.4f} kandidat valid",
        ]
    else:
        lines.append("  Tidak ada sampel valid.")
    return "\n".join(lines)
