"""Tes M2: DesignSpace (brief §3, §7)."""

from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Any

import numpy as np
import pytest

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import ArchSpec, DesignConfig, Workload
from cfbo.space import DesignSpace, count_factor_pairs, divisors, factor_pairs


def brute_pairs(d: int) -> list[tuple[int, int]]:
    """Definisi langsung brief: semua (t1,t2) dengan t1*t2 membagi D."""
    return [(a, b) for a in range(1, d + 1) for b in range(1, d + 1) if d % (a * b) == 0]


def small_arch(arch: ArchSpec) -> ArchSpec:
    """Arsitektur kecil (2*1*1*1 opsi) agar ruang kecil dapat dienumerasi penuh."""
    return arch.model_copy(
        update=dict(
            pe_array_options=[(8, 8)],
            b_l1_options=[64],
            b_l2_options=[32],
            loop_orders=["MNK", "KMN"],
        )
    )


def make(**over: Any) -> DesignConfig:
    base: dict[str, Any] = dict(
        tm1=1, tn1=1, tk1=1, tm2=1, tn2=1, tk2=1,
        loop_order="MNK", px=8, py=8, b_l1=64, b_l2=32,
    )  # fmt: skip
    base.update(over)
    return DesignConfig(**base)


# ---------------------------------------------------------- pasangan faktor
def test_divisors() -> None:
    assert divisors(1) == [1]
    assert divisors(12) == [1, 2, 3, 4, 6, 12]
    assert divisors(784) == [1, 2, 4, 7, 8, 14, 16, 28, 49, 56, 98, 112, 196, 392, 784]


@pytest.mark.parametrize("d", [1, 2, 4, 6, 12, 16, 30])
def test_factor_pairs_match_brief_definition(d: int) -> None:
    assert sorted(factor_pairs(d)) == sorted(brute_pairs(d))
    assert len(set(factor_pairs(d))) == len(factor_pairs(d))  # tanpa duplikat


def test_factor_pairs_hand_computed_d4() -> None:
    # D=4: T=t1*t2 ∈ {1,2,4}; T=1: (1,1); T=2: (1,2),(2,1); T=4: (1,4),(2,2),(4,1) -> 6 pasangan.
    assert sorted(factor_pairs(4)) == [(1, 1), (1, 2), (1, 4), (2, 1), (2, 2), (4, 1)]
    assert count_factor_pairs(4) == 6


@pytest.mark.parametrize("d", [1, 2, 4, 6, 12, 30, 784, 128, 1152, 3072])
def test_count_formula_equals_enumeration(d: int) -> None:
    assert count_factor_pairs(d) == len(brute_pairs(d))


# --------------------------------------------------------------------- size
def test_size_real_workloads_hand_computed(
    resnet: Workload, bert: Workload, arch: ArchSpec
) -> None:
    # Banyak pasangan per dimensi D = Π_p (a+1)(a+2)/2 untuk D = Π p^a.
    # ResNet: 784=2^4*7^2 -> 15*6=90 ; 128=2^7 -> 36 ; 1152=2^7*3^2 -> 36*6=216
    #   pasangan = 90*36*216 = 699.840 ; x 6^4 (loop, PE, b_l1, b_l2) = 906.992.640
    # BERT: 512=2^9 -> 55 ; 3072=2^10*3 -> 66*3=198 ; 768=2^8*3 -> 45*3=135
    #   pasangan = 55*198*135 = 1.470.150 ; x 1296 = 1.905.314.400
    assert DesignSpace(resnet, arch).size() == 906_992_640
    assert DesignSpace(bert, arch).size() == 1_905_314_400


def test_size_equals_full_enumeration_on_tiny_workload(arch: ArchSpec) -> None:
    w = Workload(id="tiny", M=4, N=6, K=2)  # pasangan: 6 * 9 * 3 = 162 ; x 2 loop = 324
    a = small_arch(arch)
    space = DesignSpace(w, a)
    assert space.size() == 324

    # Enumerasi penuh via grid mentah t1,t2 ∈ 1..D tiap dimensi, disaring `contains`
    # (independen dari daftar pasangan internal).
    grid = 0
    hashes = set()
    for tm1, tm2, tn1, tn2, tk1, tk2 in itertools.product(
        range(1, 5), range(1, 5), range(1, 7), range(1, 7), range(1, 3), range(1, 3)
    ):
        for lo in a.loop_orders:
            c = make(tm1=tm1, tm2=tm2, tn1=tn1, tn2=tn2, tk1=tk1, tk2=tk2, loop_order=lo)
            if space.contains(c):
                grid += 1
                hashes.add(c.config_hash())
    assert grid == 324 == len(hashes) == space.size()


# ------------------------------------------------------------------- sample
def test_sample_is_always_contained_and_never_factor_error(
    resnet: Workload, arch: ArchSpec
) -> None:
    space = DesignSpace(resnet, arch)
    checker = ConstraintChecker(resnet, arch)
    rng = np.random.default_rng(0)
    for _ in range(2000):
        c = space.sample(rng)
        assert space.contains(c)
        assert resnet.M % (c.tm1 * c.tm2) == 0
        assert resnet.N % (c.tn1 * c.tn2) == 0
        assert resnet.K % (c.tk1 * c.tk2) == 0
        assert "FACTOR_DIVISIBILITY_ERROR" not in [d.code for d in checker.check(c)]


def test_sample_is_deterministic_per_seed(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    a = [space.sample(np.random.default_rng(7)) for _ in range(3)]
    b = [space.sample(np.random.default_rng(7)) for _ in range(3)]
    assert a == b
    rng1, rng2 = np.random.default_rng(1), np.random.default_rng(2)
    assert [space.sample(rng1) for _ in range(20)] != [space.sample(rng2) for _ in range(20)]


def test_sample_is_uniform_over_pairs_per_dimension(arch: ArchSpec) -> None:
    # M=4 punya 6 pasangan; N=K=1 punya 1. 12000 tarikan -> harapan 2000 per pasangan
    # (simpangan baku ≈ 41; toleransi ±300 > 7 sigma).
    space = DesignSpace(Workload(id="u", M=4, N=1, K=1), small_arch(arch))
    rng = np.random.default_rng(0)
    cnt = Counter((c.tm1, c.tm2) for c in (space.sample(rng) for _ in range(12_000)))
    assert set(cnt) == set(factor_pairs(4))
    for pair, n in cnt.items():
        assert abs(n - 2000) < 300, (pair, n)


def test_sample_covers_all_option_values(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    rng = np.random.default_rng(3)
    cs = [space.sample(rng) for _ in range(3000)]
    assert {c.loop_order for c in cs} == set(arch.loop_orders)
    assert {(c.px, c.py) for c in cs} == {tuple(p) for p in arch.pe_array_options}
    assert {c.b_l1 for c in cs} == set(arch.b_l1_options)
    assert {c.b_l2 for c in cs} == set(arch.b_l2_options)


# --------------------------------------------------------------- candidates
def test_candidates_unique_contained_and_excluded(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    first = space.candidates(50, np.random.default_rng(0))
    assert len(first) == 50
    assert len({c.config_hash() for c in first}) == 50
    assert all(space.contains(c) for c in first)

    banned = {c.config_hash() for c in first}
    second = space.candidates(50, np.random.default_rng(0), exclude=banned)
    assert len(second) == 50 and len({c.config_hash() for c in second}) == 50
    assert banned.isdisjoint(c.config_hash() for c in second)


def test_candidates_deterministic_per_rng_seed(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    a = space.candidates(30, np.random.default_rng(5))
    b = space.candidates(30, np.random.default_rng(5))
    assert a == b


def test_candidates_fails_loudly_when_space_exhausted(arch: ArchSpec) -> None:
    one = DesignSpace(
        Workload(id="one", M=1, N=1, K=1),
        arch.model_copy(
            update=dict(
                pe_array_options=[(8, 8)], b_l1_options=[64], b_l2_options=[32], loop_orders=["MNK"]
            )
        ),
    )
    assert one.size() == 1
    rng = np.random.default_rng(0)
    only = one.candidates(1, rng)
    assert len(only) == 1
    with pytest.raises(ValueError):
        one.candidates(2, rng)  # meminta lebih banyak daripada ukuran ruang
    with pytest.raises(RuntimeError):
        one.candidates(1, rng, exclude={only[0].config_hash()})  # semua sudah dikecualikan


# ----------------------------------------------------------------- contains
def test_contains_rejects_out_of_domain(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    ok = make(tm1=4, tm2=7, tn1=4, tn2=8, tk1=8, tk2=9, px=16, py=16, b_l1=512, b_l2=128)
    assert space.contains(ok)
    # TM=15 tidak membagi 784
    assert not space.contains(make(tm1=5, tm2=3))
    # (px,py) harus salah satu pasangan terurut yang terdaftar
    assert not space.contains(make(px=7, py=7))
    assert not space.contains(make(px=8, py=16))  # (16,8) terdaftar, (8,16) tidak
    assert not space.contains(make(b_l1=100))
    assert not space.contains(make(b_l2=100))


# ------------------------------------------------------------------- encode
def test_encode_shape_and_range(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    cs = space.candidates(500, np.random.default_rng(0))
    x = space.encode(cs)
    assert x.shape == (500, 16)
    assert x.dtype == np.float64
    assert np.all(x >= 0.0) and np.all(x <= 1.0)
    assert np.allclose(x[:, 6:12].sum(axis=1), 1.0)  # one-hot loop_order


def test_encode_hand_computed(arch: ArchSpec) -> None:
    # Workload kubus 16 (log2 D = 4).
    # tm1=4 -> 2/4=0,5 ; tn1=2 -> 1/4=0,25 ; tk1=16 -> 4/4=1 ;
    # tm2=1 -> 0 ; tn2=8 -> 3/4=0,75 ; tk2=1 -> 0
    # loop_order KMN = indeks 4 dalam [MNK,MKN,NMK,NKM,KMN,KNM]
    # px=16: log2=4, min 8 (3), maks 64 (6) -> (4-3)/(6-3) = 1/3
    # py=8 : log2=3, min 8 (3), maks 32 (5) -> 0
    # b_l1=256: log2=8, min 64 (6), maks 2048 (11) -> 2/5 = 0,4
    # b_l2=64 : log2=6, min 32 (5), maks 1024 (10) -> 1/5 = 0,2
    space = DesignSpace(Workload(id="cube16", M=16, N=16, K=16), arch)
    c = make(
        tm1=4, tn1=2, tk1=16, tm2=1, tn2=8, tk2=1,
        loop_order="KMN", px=16, py=8, b_l1=256, b_l2=64,
    )  # fmt: skip
    expected = [0.5, 0.25, 1.0, 0.0, 0.75, 0.0, 0, 0, 0, 0, 1, 0, 1 / 3, 0.0, 0.4, 0.2]
    assert space.contains(c)
    assert space.encode([c])[0] == pytest.approx(expected)


def test_encode_dimension_of_size_one_gives_zero(arch: ArchSpec) -> None:
    space = DesignSpace(Workload(id="d1", M=1, N=1, K=1), arch)
    x = space.encode([make()])
    assert np.all(x[0, :6] == 0.0)  # tanpa pembagian dengan log2(1) = 0
    assert np.all(np.isfinite(x))


def test_encode_distinguishes_kmn_from_knm(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    base = dict(tm1=4, tm2=7, tn1=4, tn2=8, tk1=8, tk2=9)
    x = space.encode([make(**base, loop_order="KMN"), make(**base, loop_order="KNM")])
    assert not np.array_equal(x[0], x[1])
    assert np.array_equal(x[0, :6], x[1, :6]) and np.array_equal(x[0, 12:], x[1, 12:])


def test_encode_empty_input(resnet: Workload, arch: ArchSpec) -> None:
    assert DesignSpace(resnet, arch).encode([]).shape == (0, 16)


# ----------------------------------------------------------------- describe
def test_describe_contains_domain_facts(resnet: Workload, arch: ArchSpec) -> None:
    text = DesignSpace(resnet, arch).describe()
    for needle in (
        "784", "128", "1152",
        "MNK", "MKN", "NMK", "NKM", "KMN", "KNM",
        "(8, 8)", "(16, 8)", "(16, 16)", "(32, 16)", "(32, 32)", "(64, 32)",
        "[64, 128, 256, 512, 1024, 2048]",
        "[32, 64, 128, 256, 512, 1024]",
        "tm1", "tn1", "tk1", "tm2", "tn2", "tk2", "loop_order", "px", "py", "b_l1", "b_l2",
    ):  # fmt: skip
        assert needle in text, needle
    for forbidden in ("divisors", "divide", "[1, 2, 4, 7, 8,"):  # v3.6: tanpa petunjuk kendala
        assert forbidden not in text, forbidden


def test_describe_is_deterministic_and_workload_specific(
    resnet: Workload, bert: Workload, arch: ArchSpec
) -> None:
    assert DesignSpace(resnet, arch).describe() == DesignSpace(resnet, arch).describe()
    assert DesignSpace(resnet, arch).describe() != DesignSpace(bert, arch).describe()


def test_no_float_nan_in_log_features(bert: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(bert, arch)
    x = space.encode(space.candidates(200, np.random.default_rng(1)))
    assert not np.isnan(x).any()
    assert math.isfinite(float(x.sum()))


# ----------------------------------------------------- options_ok (M2b, keputusan M2 #1)
def test_options_ok_ignores_divisibility_but_checks_categorical_options(
    resnet: Workload, arch: ArchSpec
) -> None:
    space = DesignSpace(resnet, arch)
    nondividing = make(tm1=5, tm2=3)  # TM=15 tidak membagi 784
    assert not space.contains(nondividing)  # contains tetap ketat
    assert space.options_ok(nondividing)  # tetapi opsi kategorikalnya sah
    assert not space.options_ok(make(px=7, py=7))
    assert not space.options_ok(make(px=8, py=16))  # (16,8) terdaftar, (8,16) tidak
    assert not space.options_ok(make(b_l1=100))
    assert not space.options_ok(make(b_l2=100))


def test_contains_implies_options_ok(resnet: Workload, arch: ArchSpec) -> None:
    space = DesignSpace(resnet, arch)
    for c in space.candidates(300, np.random.default_rng(0)):
        assert space.contains(c) and space.options_ok(c)


def test_options_ok_respects_reduced_loop_orders(arch: ArchSpec) -> None:
    space = DesignSpace(Workload(id="t", M=4, N=4, K=4), small_arch(arch))  # loop: MNK, KMN
    assert space.options_ok(make(loop_order="KMN"))
    assert not space.options_ok(make(loop_order="NKM"))
