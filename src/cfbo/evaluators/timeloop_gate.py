"""Pemeriksa kriteria gerbang Timeloop 2-5 (brief §5, M4). Milik Orang 1.

Kriteria 1 (Docker menjalankan contoh bawaan) tidak bisa diperiksa dari kode: ia dikonfirmasi
manual dan dimasukkan sebagai argumen `criterion_1_ok`. Putusan "timeloop" hanya bila kelima
kriteria lulus; selain itu "analytical_v2". Skrip pemanggil: `scripts/timeloop_gate.py`.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import ArchSpec, DesignConfig, LoopOrder, Workload
from cfbo.evaluators.timeloop import TimeloopEvaluator, TimeloopRunError
from cfbo.evaluators.timeloop_stats import TimeloopStats, parse_stats
from cfbo.space import DesignSpace

__all__ = [
    "Criterion",
    "check_criterion_2_3",
    "check_criterion_4",
    "check_criterion_5",
    "pick_valid_candidates",
    "render_report",
    "verdict",
]

ORDERS: tuple[LoopOrder, ...] = ("MNK", "MKN", "NMK", "NKM", "KMN", "KNM")
M2_SQ_TO_MM2 = 1e6  # 1 m^2 = 1e6 mm^2


@dataclass(frozen=True)
class Criterion:
    number: int
    name: str
    passed: bool | None  # None = belum dikonfirmasi
    detail: str


def pick_valid_candidates(
    workload: Workload, arch: ArchSpec, n: int, seed: int, *, max_tries: int = 200_000
) -> list[DesignConfig]:
    """`n` config unik yang lolos ConstraintChecker (deterministik menurut `seed`)."""
    space, checker = DesignSpace(workload, arch), ConstraintChecker(workload, arch)
    rng = np.random.default_rng(seed)
    picked: dict[str, DesignConfig] = {}
    for _ in range(max_tries):
        cfg = space.sample(rng)
        if not checker.check(cfg):
            picked.setdefault(cfg.config_hash(), cfg)
            if len(picked) == n:
                return list(picked.values())
    raise RuntimeError(f"hanya {len(picked)} dari {n} kandidat valid setelah {max_tries} sampel")


def _result(ev: TimeloopEvaluator, cfg: DesignConfig) -> dict:
    case = ev.case_dir(cfg)
    return json.loads((case / "result.json").read_text(encoding="utf-8"))  # type: ignore[no-any-return]


def _stats_text(ev: TimeloopEvaluator, cfg: DesignConfig) -> str:
    case = ev.case_dir(cfg)
    return (case / _result(ev, cfg)["stats_file"]).read_text(encoding="utf-8")


def _access_vector(stats: TimeloopStats) -> tuple[tuple[str, str, int], ...]:
    return tuple(
        (lv, t, ts.accesses)
        for lv, ls in stats.levels.items()
        for t, ts in sorted(ls.tensors.items())
    )


# --------------------------------------------------------------------------- kriteria 5
def check_criterion_5(
    ev: TimeloopEvaluator,
    base: DesignConfig,
    orders: Sequence[LoopOrder] = ORDERS,
) -> Criterion:
    """Mengubah loop_order mengubah jumlah akses pada >= 1 kasus (config `base` yang valid)."""
    name = "mengubah loop_order mengubah jumlah akses"
    groups: dict[tuple, list[str]] = defaultdict(list)
    for order in orders:
        cfg = base.model_copy(update={"loop_order": order})
        res = ev.evaluate(cfg)
        if not res.valid:
            return Criterion(5, name, False, f"{order}: evaluasi gagal: {res.diagnostics}")
        groups[_access_vector(parse_stats(_stats_text(ev, cfg)))].append(order)
    detail = f"{len(groups)} vektor akses berbeda dari {len(orders)} loop_order: " + "; ".join(
        "=".join(g) for g in groups.values()
    )
    return Criterion(5, name, len(groups) >= 2, detail)


# --------------------------------------------------------------------------- kriteria 4
def check_criterion_4(ev: TimeloopEvaluator, cfgs: Sequence[DesignConfig]) -> Criterion:
    """Input sama -> output sama: dua kali evaluasi menghasilkan PPA dan stats identik."""
    name = "input sama menghasilkan output sama"
    diffs: list[str] = []
    for cfg in cfgs:
        first = ev.evaluate(cfg)
        text1, raw1 = _stats_text(ev, cfg), _result(ev, cfg)
        second = ev.evaluate(cfg)
        text2, raw2 = _stats_text(ev, cfg), _result(ev, cfg)
        same = (
            first.valid
            and second.valid
            and (first.energy_uj, first.latency_cycles) == (second.energy_uj, second.latency_cycles)
            and text1 == text2
            and raw1["cycles"] == raw2["cycles"]
            and raw1["energy_j"] == raw2["energy_j"]
        )
        if not same:
            diffs.append(cfg.config_hash()[:12])
    detail = f"{len(cfgs) - len(diffs)}/{len(cfgs)} config identik pada dua evaluasi" + (
        f"; berbeda: {', '.join(diffs)}" if diffs else ""
    )
    return Criterion(4, name, not diffs and bool(cfgs), detail)


# ------------------------------------------------------------------------ kriteria 2 dan 3
def check_criterion_2_3(
    evaluators: Mapping[str, TimeloopEvaluator],
    cfgs: Mapping[str, Sequence[DesignConfig]],
) -> tuple[Criterion, Criterion]:
    """2: kandidat valid dievaluasi tanpa error; 3: energi, siklus, area terbaca dan > 0."""
    ok = readable = total = 0
    problems: list[str] = []
    per_workload: list[str] = []
    for wid, ev in evaluators.items():
        w_ok = 0
        for cfg in cfgs[wid]:
            total += 1
            try:
                res = ev.evaluate(cfg)
            except TimeloopRunError as exc:
                problems.append(f"{wid} {cfg.config_hash()[:12]}: {str(exc)[-300:]}")
                continue
            if not res.valid:
                msg = "; ".join(d.raw_message or d.code for d in res.diagnostics)
                problems.append(f"{wid} {cfg.config_hash()[:12]}: {msg[:300]}")
                continue
            w_ok += 1
            raw = _result(ev, cfg)
            energy = sum(raw["energy_j"].values())
            area_mm2 = sum(raw["area_m2"].values()) * M2_SQ_TO_MM2
            if all(math.isfinite(v) and v > 0 for v in (energy, raw["cycles"], area_mm2)):
                readable += 1
            else:
                problems.append(f"{wid} {cfg.config_hash()[:12]}: nilai tak terbaca/nol")
        ok += w_ok
        per_workload.append(f"{wid} {w_ok}/{len(cfgs[wid])}")
    tail = ("; masalah: " + " | ".join(problems[:5])) if problems else ""
    c2 = Criterion(
        2,
        "kandidat valid dievaluasi tanpa error",
        ok == total and total > 0,
        f"{ok}/{total} tanpa error ({', '.join(per_workload)}){tail}",
    )
    c3 = Criterion(
        3,
        "energi, siklus, dan area terbaca",
        readable == total and total > 0,
        f"{readable}/{total} hasil dengan energi, siklus, dan area Timeloop terbaca (> 0)",
    )
    return c2, c3


# ------------------------------------------------------------------------- putusan, laporan
def verdict(criteria: Sequence[Criterion], criterion_1_ok: bool | None) -> str:
    by_number = {c.number: c for c in criteria}
    passed_2_5 = all(n in by_number and by_number[n].passed is True for n in (2, 3, 4, 5))
    return "timeloop" if criterion_1_ok is True and passed_2_5 else "analytical_v2"


def _label(passed: bool | None) -> str:
    return {True: "LULUS", False: "GAGAL", None: "BELUM DIKONFIRMASI"}[passed]


def render_report(criteria: Sequence[Criterion], criterion_1_ok: bool | None) -> str:
    lines = ["# Laporan gerbang Timeloop (M4)", ""]
    lines += [
        f"## Kriteria 1: Docker menjalankan contoh bawaan: {_label(criterion_1_ok)}",
        "Dikonfirmasi manual (tidak diperiksa oleh kode).",
        "",
    ]
    for c in sorted(criteria, key=lambda c: c.number):
        lines += [f"## Kriteria {c.number}: {c.name}: {_label(c.passed)}", c.detail, ""]
    lines.append(f"**Putusan backend: {verdict(criteria, criterion_1_ok)}**")
    return "\n".join(lines)
