"""Tes M3: optimum referensi (pencarian menyeluruh tervektorisasi), brief §8 M3."""

from __future__ import annotations

import dataclasses
import itertools
import json
import math

import numpy as np
import pytest

from cfbo.contracts import ArchSpec, DesignConfig, Workload
from cfbo.evaluators.analytical import AnalyticalEvaluator, compute_metrics
from cfbo.evaluators.reference import (
    OptimumResult,
    find_optimum,
    metrics_vec_for_configs,
    optimum_record,
    verify_optimum,
)
from cfbo.space import DesignSpace, factor_pairs

TINY = Workload(id="tiny", M=4, N=4, K=2)


def tiny_arch(arch: ArchSpec) -> ArchSpec:
    """Ruang kecil (5184 titik) yang tetap memuat pemangkasan PE/area/L1/L2.

    Area (1,15*[P*0,0008 + P*(b_l1/1024)*0,004 + b_l2*0,002]):
      (8,8)  b1=64 b2=32 -> 0,15088   (8,8)  b1=512 b2=256 -> 0,79488
      (16,8) b1=64 b2=32 -> 0,22816   (16,8) b1=512 b2=256 -> 1,00096 (> 0,9: dipangkas)
    """
    return arch.model_copy(
        update=dict(
            pe_array_options=[(8, 8), (16, 8)],
            b_l1_options=[64, 512],
            b_l2_options=[32, 256],
            area=arch.area.model_copy(update={"a_max_mm2": 0.9}),
        )
    )


def zero_clock() -> float:
    return 0.0


def brute_force(workload: Workload, arch: ArchSpec) -> tuple[float, int, int, set[DesignConfig]]:
    """Enumerasi penuh lewat evaluator utama: (EDP terbaik, #valid, ukuran ruang, pemenang)."""
    ev = AnalyticalEvaluator(workload, arch, clock=zero_clock)
    best, n_valid, size = math.inf, 0, 0
    scored: list[tuple[float, DesignConfig]] = []
    for pm, pn, pk, lo, pe, b1, b2 in itertools.product(
        factor_pairs(workload.M),
        factor_pairs(workload.N),
        factor_pairs(workload.K),
        arch.loop_orders,
        arch.pe_array_options,
        arch.b_l1_options,
        arch.b_l2_options,
    ):
        cfg = DesignConfig(
            tm1=pm[0], tm2=pm[1], tn1=pn[0], tn2=pn[1], tk1=pk[0], tk2=pk[1],
            loop_order=lo, px=pe[0], py=pe[1], b_l1=b1, b_l2=b2,
        )  # fmt: skip
        size += 1
        r = ev.evaluate(cfg)
        if r.valid:
            assert r.edp is not None
            n_valid += 1
            scored.append((r.edp, cfg))
            best = min(best, r.edp)
    winners = {c for e, c in scored if e <= best * (1 + 1e-12)}
    return best, n_valid, size, winners


# ----------------------------------------------------------- kernel vektor vs skalar
@pytest.mark.parametrize("which", ["resnet", "bert"])
def test_vector_kernels_match_scalar_evaluator(
    which: str, resnet: Workload, bert: Workload, arch: ArchSpec
) -> None:
    w = resnet if which == "resnet" else bert
    cfgs = DesignSpace(w, arch).candidates(1000, np.random.default_rng(2026))
    assert len({c.loop_order for c in cfgs}) == 6  # semua loop_order tercakup
    vec = metrics_vec_for_configs(w, arch, cfgs)
    worst = 0.0
    for i, c in enumerate(cfgs):
        m = compute_metrics(w, arch, c)
        pairs = (
            (vec["dram"][i], m.dram_bytes),
            (vec["sram"][i], m.sram_bytes),
            (vec["compute"][i], m.compute_cycles),
            (vec["energy_pj"][i], m.energy_pj),
            (vec["latency"][i], m.latency_cycles),
        )
        for got, want in pairs:
            worst = max(worst, abs(got - want) / abs(want))
    assert worst < 1e-9


# ------------------------------------------------------ pencarian vs brute force (tiny)
def test_find_optimum_equals_brute_force_on_tiny_space(arch: ArchSpec) -> None:
    a = tiny_arch(arch)
    best, n_valid, size, winners = brute_force(TINY, a)
    res = find_optimum(TINY, a, clock=zero_clock)
    assert size == DesignSpace(TINY, a).size() == res.size == 5184
    assert res.n_valid == n_valid
    assert 0 < n_valid < size  # ada yang dipangkas (PE/area/L1/L2)
    assert res.edp == pytest.approx(best, rel=1e-12)
    assert res.edp_vector == pytest.approx(best, rel=1e-9)
    assert res.config in winners
    assert 1 <= res.n_at_optimum <= len(winners)
    assert res.label == "exact"
    assert res.workload_id == "tiny"


def test_optimum_config_is_valid_and_in_space(arch: ArchSpec) -> None:
    a = tiny_arch(arch)
    res = find_optimum(TINY, a, clock=zero_clock)
    assert DesignSpace(TINY, a).contains(res.config)
    r = AnalyticalEvaluator(TINY, a, clock=zero_clock).evaluate(res.config)
    assert r.valid
    assert r.edp == pytest.approx(res.edp, rel=1e-12)
    assert res.energy_uj == pytest.approx(r.energy_uj, rel=1e-12)
    assert res.latency_cycles == pytest.approx(r.latency_cycles, rel=1e-12)
    assert res.area_mm2 == pytest.approx(r.area_mm2, rel=1e-12)


def test_search_is_independent_of_chunk_size(arch: ArchSpec) -> None:
    a = tiny_arch(arch)
    big = find_optimum(TINY, a, clock=zero_clock)
    small = find_optimum(TINY, a, chunk_size=7, clock=zero_clock)
    assert small.config == big.config
    assert small.edp == big.edp
    assert small.n_valid == big.n_valid


def test_progress_callback_is_called(arch: ArchSpec) -> None:
    msgs: list[str] = []
    find_optimum(TINY, tiny_arch(arch), progress=msgs.append, clock=zero_clock)
    assert msgs and all(isinstance(m, str) for m in msgs)


def test_wall_time_uses_injected_clock(arch: ArchSpec) -> None:
    ticks = iter([5.0, 9.0])
    res = find_optimum(TINY, tiny_arch(arch), clock=lambda: next(ticks))
    assert res.wall_time_s == pytest.approx(4.0)


# ------------------------------------------------------------------------ verifikasi
def test_verify_optimum_passes_for_true_optimum(arch: ArchSpec) -> None:
    a = tiny_arch(arch)
    res = find_optimum(TINY, a, clock=zero_clock)
    rep = verify_optimum(TINY, a, res, n_random=1000, seed=0)
    assert rep.ok
    assert rep.optimum_rel_error < 1e-9
    assert rep.vector_vs_scalar_max_rel_error < 1e-9
    assert rep.n_random == 1000
    assert rep.n_sampled_better_than_optimum == 0


def test_verify_optimum_fails_when_a_better_config_exists(arch: ArchSpec) -> None:
    a = tiny_arch(arch)
    res = find_optimum(TINY, a, clock=zero_clock)
    # "Optimum" palsu: config valid yang jelas lebih buruk, dengan EDP-nya sendiri dari evaluator.
    ev = AnalyticalEvaluator(TINY, a, clock=zero_clock)
    cfgs = DesignSpace(TINY, a).candidates(2000, np.random.default_rng(0))
    worse = max((c for c in cfgs if ev.evaluate(c).valid), key=lambda c: ev.evaluate(c).edp or 0.0)
    r = ev.evaluate(worse)
    fake = dataclasses.replace(
        res, config=worse, edp=r.edp, edp_vector=r.edp,
        energy_uj=r.energy_uj, latency_cycles=r.latency_cycles, area_mm2=r.area_mm2,
    )  # fmt: skip
    rep = verify_optimum(TINY, a, fake, n_random=1000, seed=0)
    assert not rep.ok
    assert rep.n_sampled_better_than_optimum > 0


# --------------------------------------------------------------------- rekaman JSON
def test_optimum_record_is_json_serialisable_and_traceable(arch: ArchSpec) -> None:
    a = tiny_arch(arch)
    res = find_optimum(TINY, a, clock=zero_clock)
    rep = verify_optimum(TINY, a, res, n_random=200, seed=0)
    rec = optimum_record(res, TINY, a, rep)
    json.dumps(rec)  # tidak melempar
    for key in (
        "workload", "M", "N", "K", "backend", "label", "edp", "log10_edp", "config",
        "energy_uj", "latency_cycles", "area_mm2", "n_valid", "size", "vmr_exact",
        "n_at_optimum", "arch_sha256", "wall_time_s", "verification",
    ):  # fmt: skip
        assert key in rec, key
    assert rec["backend"] == "analytical_v2" and rec["label"] == "exact"
    assert rec["log10_edp"] == pytest.approx(math.log10(rec["edp"]))
    assert rec["vmr_exact"] == pytest.approx(rec["n_valid"] / rec["size"])
    assert DesignConfig.model_validate(rec["config"]) == res.config
    other = arch.model_copy(update={"pe_max": 512})
    assert optimum_record(res, TINY, other, rep)["arch_sha256"] != rec["arch_sha256"]


def test_optimum_result_is_frozen(arch: ArchSpec) -> None:
    res = find_optimum(TINY, tiny_arch(arch), clock=zero_clock)
    assert isinstance(res, OptimumResult)
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.edp = 1.0  # type: ignore[misc]
