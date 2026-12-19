"""Tes M3: model analytical_v2 (brief §5). Semua angka dihitung tangan (lihat komentar).

Rumus (koefisien dari configs/arch.yaml):
  DRAM_B = M*K*f_A(n) + K*N*f_B(n) + 4*M*N*(2*f_C(n)-1)
  SRAM_B = nM*nN*nK*[TM*TK*f_A(c) + TK*TN*f_B(c) + 4*TM*TN*(2*f_C(c)-1)]
  E_pJ   = 80*DRAM_B + 8*sqrt(b_l2/256)*SRAM_B + 0,15*sqrt(b_l1/512)*10*MACs + 0,8*MACs
  compute = nM*nN*nK*cM*cN*cK*tm1*tn1*tk1 ; latency = max(compute, SRAM_B/128, DRAM_B/16)
  EDP = (E_pJ/1e6)*latency
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pytest

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import ArchSpec, DesignConfig, Evaluator, Workload
from cfbo.evaluators.analytical import AnalyticalEvaluator, compute_metrics, refetch_factors
from cfbo.space import DesignSpace

CUBE8 = Workload(id="cube8", M=8, N=8, K=8)
CUBE64 = Workload(id="cube64", M=64, N=64, K=64)


def zero_clock() -> float:
    return 0.0


def e1(**over: Any) -> DesignConfig:
    """Contoh kecil E1 pada kubus 8 (hitungan tangan).

    t1=2, t2=2 di semua dimensi -> TM=TN=TK=4, n=(2,2,2). px=py=8 -> ux=min(8,2)=2, uy=2,
    c=(cM,cN,cK)=(1,1,2). MACs = 512. b_l1=512 (sqrt=1), b_l2=256 (sqrt=1).
    L1 = 2*2+2*2+4*2*2 = 24 <= 512 ; L2 = 16+16+64 = 96 B <= 256 KB ;
    area = 1,15*[64*0,0008 + 64*0,5*0,004 + 256*0,002] = 1,15*0,6912 = 0,79488 <= 5.
    """
    base: dict[str, Any] = dict(
        tm1=2, tn1=2, tk1=2, tm2=2, tn2=2, tk2=2,
        loop_order="MNK", px=8, py=8, b_l1=512, b_l2=256,
    )  # fmt: skip
    base.update(over)
    return DesignConfig(**base)


def e3(px: int, py: int) -> DesignConfig:
    """Contoh E3 pada kubus 64: tile L2 tunggal (n=(1,1,1)), t1=2, t2=32; b_l1=64, b_l2=32."""
    return DesignConfig(
        tm1=2, tn1=2, tk1=2, tm2=32, tn2=32, tk2=32,
        loop_order="MNK", px=px, py=py, b_l1=64, b_l2=32,
    )  # fmt: skip


# ----------------------------------------------------------------- faktor muat-ulang
@pytest.mark.parametrize(
    ("order", "expected"),
    [
        # counts M=2, N=3, K=4 ; urutan hasil (f_A, f_B, f_C)
        # A=(M,K) tak relevan N ; B=(K,N) tak relevan M ; C=(M,N) tak relevan K.
        # f_X = count_r bila ada loop di dalam r dengan count>1, selain itu 1.
        ("MNK", (3, 2, 1)),  # in(N)=[K]>1 ->3 ; in(M)=[N,K] ->2 ; in(K)=[] ->1
        ("MKN", (1, 2, 4)),  # in(N)=[] ->1 ; in(M)=[K,N] ->2 ; in(K)=[N]>1 ->4
        ("NMK", (3, 2, 1)),  # in(N)=[M,K] ->3 ; in(M)=[K] ->2 ; in(K)=[] ->1
        ("NKM", (3, 1, 4)),  # in(N)=[K,M] ->3 ; in(M)=[] ->1 ; in(K)=[M]>1 ->4
        ("KMN", (1, 2, 4)),  # in(N)=[] ->1 ; in(M)=[N] ->2 ; in(K)=[M,N] ->4
        ("KNM", (3, 1, 4)),  # in(N)=[M]>1 ->3 ; in(M)=[] ->1 ; in(K)=[N,M] ->4
    ],
)
def test_refetch_factors_all_six_loop_orders(order: str, expected: tuple[int, int, int]) -> None:
    assert refetch_factors(order, {"M": 2, "N": 3, "K": 4}) == expected


def test_refetch_ignores_inner_loops_with_count_one() -> None:
    # M=2,N=3,K=1, urutan MNK: f_A: in(N)=[K] count 1 (bukan >1) -> 1 ;
    # f_B: in(M)=[N,K] N=3>1 -> 2 ; f_C: in(K)=[] -> 1
    assert refetch_factors("MNK", {"M": 2, "N": 3, "K": 1}) == (1, 2, 1)
    # M=1,N=3,K=4, urutan MNK: f_A=3 ; f_B: count_M=1 -> 1 ; f_C=1
    assert refetch_factors("MNK", {"M": 1, "N": 3, "K": 4}) == (3, 1, 1)


# ---------------------------------------------------------------- contoh kecil E1
@pytest.mark.parametrize(
    ("order", "dram"),
    [
        # n=(2,2,2) -> f hanya bergantung posisi. DRAM = 64*fA + 64*fB + 256*(2*fC-1)
        ("MNK", 512),  # fA=2 fB=2 fC=1 -> 128+128+256
        ("MKN", 960),  # fA=1 fB=2 fC=2 -> 64+128+768
        ("NMK", 512),  # fA=2 fB=2 fC=1
        ("NKM", 960),  # fA=2 fB=1 fC=2 -> 128+64+768
        ("KMN", 960),  # fA=1 fB=2 fC=2
        ("KNM", 960),  # fA=2 fB=1 fC=2
    ],
)
def test_e1_dram_and_sram_per_loop_order(arch: ArchSpec, order: str, dram: int) -> None:
    m = compute_metrics(CUBE8, arch, e1(loop_order=order))
    assert m.dram_bytes == dram
    # c=(1,1,2): semua count_r = 1 -> semua f = 1 -> SRAM = 8*[16+16+64*1] = 768
    assert m.sram_bytes == 768
    assert m.macs == 512


def test_e1_full_numbers_mnk(arch: ArchSpec) -> None:
    # E = 80*512 + 8*1*768 + 0,15*1*10*512 + 0,8*512 = 40960 + 6144 + 768 + 409,6 = 48281,6
    # compute = 8*(1*1*2)*8 = 128 ; SRAM/128 = 6 ; DRAM/16 = 32 -> latency 128 (compute)
    # EDP = 48281,6e-6 * 128 = 6,1800448
    m = compute_metrics(CUBE8, arch, e1())
    assert m.energy_pj == pytest.approx(48281.6, rel=1e-12)
    assert m.compute_cycles == 128
    assert m.latency_cycles == pytest.approx(128.0)
    assert m.bound == "compute"
    r = AnalyticalEvaluator(CUBE8, arch, clock=zero_clock).evaluate(e1())
    assert r.valid and r.diagnostics == []
    assert r.energy_uj == pytest.approx(0.0482816, rel=1e-12)
    assert r.latency_cycles == pytest.approx(128.0)
    assert r.edp == pytest.approx(6.1800448, rel=1e-12)
    assert r.area_mm2 == pytest.approx(0.79488)
    assert r.backend == "analytical_v2"


def test_e1_loop_order_changes_edp(arch: ArchSpec) -> None:
    # KMN: DRAM = 960 ; E = 76800 + 6144 + 768 + 409,6 = 84121,6 ; latency tetap 128
    # (DRAM/16 = 60 < 128) ; EDP = 84121,6e-6 * 128 = 10,7675648
    ev = AnalyticalEvaluator(CUBE8, arch, clock=zero_clock)
    a = ev.evaluate(e1(loop_order="MNK")).edp
    b = ev.evaluate(e1(loop_order="KMN")).edp
    assert a == pytest.approx(6.1800448, rel=1e-12)
    assert b == pytest.approx(10.7675648, rel=1e-12)
    assert a != b


@pytest.mark.parametrize(
    ("b_l1", "b_l2", "energy_pj"),
    [
        # E = 80*512 + 8*sqrt(b_l2/256)*768 + 0,15*sqrt(b_l1/512)*10*512 + 0,8*512
        (512, 256, 48281.6),  # 40960 + 6144 + 768 + 409,6
        (2048, 256, 49049.6),  # sqrt(4)=2 -> rf 1536 : 40960 + 6144 + 1536 + 409,6
        (512, 1024, 54425.6),  # sqrt(4)=2 -> sram 12288 : 40960 + 12288 + 768 + 409,6
        (2048, 1024, 55193.6),  # 40960 + 12288 + 1536 + 409,6
    ],
)
def test_energy_scales_with_sqrt_of_buffer_sizes(
    arch: ArchSpec, b_l1: int, b_l2: int, energy_pj: float
) -> None:
    c = e1(b_l1=b_l1, b_l2=b_l2)
    assert compute_metrics(CUBE8, arch, c).energy_pj == pytest.approx(energy_pj, rel=1e-12)
    assert ConstraintChecker(CUBE8, arch).check(c) == []  # semua kombinasi ini valid


# -------------------------------------------------- terikat DRAM vs terikat compute (E3)
def test_more_pes_do_not_automatically_reduce_latency(arch: ArchSpec) -> None:
    # Kubus 64, satu tile L2 (n=(1,1,1)), t1=2,t2=32, urutan MNK.
    # DRAM = 4096 + 4096 + 4*4096*(2*1-1) = 24576 -> DRAM/16 = 1536 (tak bergantung PE).
    # (32,32): ux=uy=32 -> c=(1,1,32): compute = 1*32*8 = 256 ; SRAM = 24576 -> /128 = 192 -> 1536
    # (16,16): c=(2,2,32): compute = 2*2*32*8 = 1024 ; fA=cN=2, fB=cM=2, fC=1 ->
    #          SRAM = 4096*2 + 4096*2 + 16384 = 32768 -> /128 = 256 -> latency 1536
    # (8,8)  : c=(4,4,32): compute = 4*4*32*8 = 4096 ; SRAM = 49152 -> /128 = 384 -> latency 4096
    got = {}
    for px, py in [(32, 32), (16, 16), (8, 8)]:
        c = e3(px, py)
        assert ConstraintChecker(CUBE64, arch).check(c) == []
        got[(px, py)] = compute_metrics(CUBE64, arch, c)
    assert got[(32, 32)].dram_bytes == got[(16, 16)].dram_bytes == 24576
    assert got[(32, 32)].sram_bytes == 24576
    assert got[(16, 16)].sram_bytes == 32768
    assert got[(8, 8)].sram_bytes == 49152
    assert [got[k].compute_cycles for k in [(32, 32), (16, 16), (8, 8)]] == [256, 1024, 4096]
    assert got[(32, 32)].latency_cycles == pytest.approx(1536.0)
    assert got[(16, 16)].latency_cycles == pytest.approx(1536.0)  # 4x PE tidak menurunkannya
    assert got[(8, 8)].latency_cycles == pytest.approx(4096.0)
    assert got[(32, 32)].bound == "dram" and got[(16, 16)].bound == "dram"
    assert got[(8, 8)].bound == "compute"


# --------------------------------------------------------- kasus skala ResNet (tangan)
def test_resnet_scale_case_hand_computed(resnet: Workload, arch: ArchSpec) -> None:
    # tm1=4,tn1=4,tk1=8, tm2=7,tn2=8,tk2=9 -> TM=28,TN=32,TK=72 ; n=(28,4,16) ; (16,16)
    # ux=min(16,7)=7, uy=min(16,8)=8 -> c=(1,1,9). MNK.
    # DRAM: fA=n_N=4 (in(N)=[K], n_K=16>1) ; fB=n_M=28 ; fC=1
    #   = 784*1152*4 + 1152*128*28 + 4*784*128 = 3612672 + 4128768 + 401408 = 8142848
    # SRAM: c=(1,1,9) -> f=1 : n=1792 tile * (2016 + 2304 + 3584 = 7904) = 14163968
    # MACs = 784*128*1152 = 115605504
    # compute = 1792 * (1*1*9) * (4*4*8=128) = 2064384 ; SRAM/128 = 110656 ; DRAM/16 = 508928
    c = DesignConfig(
        tm1=4, tn1=4, tk1=8, tm2=7, tn2=8, tk2=9,
        loop_order="MNK", px=16, py=16, b_l1=512, b_l2=128,
    )  # fmt: skip
    m = compute_metrics(resnet, arch, c)
    assert m.dram_bytes == 8142848
    assert m.sram_bytes == 14163968
    assert m.macs == 115605504
    assert m.compute_cycles == 2064384
    assert m.latency_cycles == pytest.approx(2064384.0)
    assert m.bound == "compute"
    # E = 80*8142848 + 8*sqrt(128/256)*14163968 + 0,15*1*10*MACs + 0,8*MACs
    expected_e = (
        80 * 8142848 + 8 * math.sqrt(0.5) * 14163968 + 1.5 * 115605504 + 0.8 * 115605504
    )
    assert m.energy_pj == pytest.approx(expected_e, rel=1e-12)
    r = AnalyticalEvaluator(resnet, arch, clock=zero_clock).evaluate(c)
    assert r.valid
    assert r.edp == pytest.approx(expected_e / 1e6 * 2064384, rel=1e-12)


# ---------------------------------------------------------------- sifat umum
def test_macs_equal_m_times_n_times_k(resnet: Workload, bert: Workload, arch: ArchSpec) -> None:
    for w in (resnet, bert):
        space = DesignSpace(w, arch)
        for c in space.candidates(20, np.random.default_rng(1)):
            assert compute_metrics(w, arch, c).macs == w.M * w.N * w.K


def test_area_can_exceed_budget_inside_the_domain(resnet: Workload, arch: ArchSpec) -> None:
    # (32,32), b_l1=2048, b_l2=1024 : area 12,71808 mm2 > 5 (hitungan tangan di test_constraints)
    c = DesignConfig(
        tm1=4, tn1=4, tk1=8, tm2=7, tn2=8, tk2=9,
        loop_order="MNK", px=32, py=32, b_l1=2048, b_l2=1024,
    )  # fmt: skip
    assert DesignSpace(resnet, arch).contains(c)
    r = AnalyticalEvaluator(resnet, arch, clock=zero_clock).evaluate(c)
    assert not r.valid
    assert [d.code for d in r.diagnostics] == ["AREA_BUDGET_EXCEEDED"]
    assert (r.energy_uj, r.latency_cycles, r.area_mm2, r.edp) == (None, None, None, None)


def test_invalid_config_gets_no_ppa(resnet: Workload, arch: ArchSpec) -> None:
    c = DesignConfig(
        tm1=5, tn1=4, tk1=8, tm2=3, tn2=8, tk2=9,
        loop_order="MNK", px=16, py=16, b_l1=512, b_l2=128,
    )  # fmt: skip
    r = AnalyticalEvaluator(resnet, arch, clock=zero_clock).evaluate(c)
    assert not r.valid and r.edp is None and r.energy_uj is None
    assert [d.code for d in r.diagnostics] == ["FACTOR_DIVISIBILITY_ERROR"]


def test_deterministic_across_calls_and_instances(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    cs = space.candidates(200, np.random.default_rng(7))
    a = AnalyticalEvaluator(resnet, arch, clock=zero_clock)
    b = AnalyticalEvaluator(resnet, arch, clock=zero_clock)
    for c in cs:
        assert a.evaluate(c) == a.evaluate(c) == b.evaluate(c)


def test_validity_matches_constraint_checker_and_ppa_is_consistent(
    resnet: Workload, bert: Workload, arch: ArchSpec
) -> None:
    for w in (resnet, bert):
        ev = AnalyticalEvaluator(w, arch, clock=zero_clock)
        ck = ConstraintChecker(w, arch)
        n_valid = 0
        for c in DesignSpace(w, arch).candidates(400, np.random.default_rng(3)):
            r = ev.evaluate(c)
            assert r.valid == (ck.check(c) == [])
            if r.valid:
                n_valid += 1
                assert r.energy_uj is not None and r.latency_cycles is not None
                assert r.energy_uj > 0 and r.latency_cycles > 0
                assert r.edp == pytest.approx(r.energy_uj * r.latency_cycles, rel=1e-12)
                assert r.area_mm2 == pytest.approx(ck.area_mm2(c))
                assert math.isfinite(r.edp)
        assert n_valid > 0


def test_eval_time_uses_injected_clock(resnet: Workload, arch: ArchSpec) -> None:
    ticks = iter([1.0, 3.5])
    ev = AnalyticalEvaluator(resnet, arch, clock=lambda: next(ticks))
    c = DesignConfig(
        tm1=4, tn1=4, tk1=8, tm2=7, tn2=8, tk2=9,
        loop_order="MNK", px=16, py=16, b_l1=512, b_l2=128,
    )  # fmt: skip
    assert ev.evaluate(c).eval_time_s == pytest.approx(2.5)


def test_name_version_and_protocol(resnet: Workload, arch: ArchSpec) -> None:
    ev = AnalyticalEvaluator(resnet, arch)  # konstruktor dua argumen posisi (antarmuka M5)
    assert isinstance(ev, Evaluator)
    assert ev.name == "analytical_v2"
    assert isinstance(ev.version, str) and ev.version


# --------------------------------------------------- tanpa angka tersembunyi di kode
def test_coefficients_come_from_arch_spec(arch: ArchSpec) -> None:
    # dram_pj_per_byte 80 -> 100 menambah (100-80)*DRAM_B = 20*512 = 10240 pada E1
    a2 = arch.model_copy(
        update={"analytical": arch.analytical.model_copy(update={"dram_pj_per_byte": 100})}
    )
    assert compute_metrics(CUBE8, a2, e1()).energy_pj == pytest.approx(48281.6 + 10240)
    # bandwidth DRAM 16 -> 4: DRAM/4 = 128 -> sama dengan compute 128 (tetap 128); ->2: 256
    a3 = arch.model_copy(
        update={"analytical": arch.analytical.model_copy(update={"dram_bytes_per_cycle": 2})}
    )
    m = compute_metrics(CUBE8, a3, e1())
    assert m.latency_cycles == pytest.approx(256.0) and m.bound == "dram"


def test_precision_comes_from_arch_spec(arch: ArchSpec) -> None:
    # Output 2 B (bukan 4): DRAM = 64*2 + 64*2 + 2*64*1 = 384 ;
    # SRAM = 8*[16 + 16 + 2*16*(2*1-1)] = 8*64 = 512
    a2 = arch.model_copy(
        update={"precision_bytes": arch.precision_bytes.model_copy(update={"output": 2})}
    )
    m = compute_metrics(CUBE8, a2, e1())
    assert (m.dram_bytes, m.sram_bytes) == (384, 512)
