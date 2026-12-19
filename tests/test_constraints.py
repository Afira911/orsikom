"""Tes M2: ConstraintChecker (brief §4). Semua angka dihitung tangan (lihat komentar).

Workload ResNet: M=784, N=128, K=1152. Presisi: A=1 B, B=1 B, C=4 B.
Area: A = 1,15 * [P*0,0008 + P*(b_l1/1024)*0,004 + b_l2*0,002], P = px*py, batas 5,0 mm2.
"""

from __future__ import annotations

from typing import Any

import pytest

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import (
    ArchSpec,
    DesignConfig,
    EvalResult,
    Workload,
    violation_severity,
)


def cfg(**over: Any) -> DesignConfig:
    """Konfigurasi dasar VALID untuk ResNet (hitungan tangan di bawah).

    TM=4*7=28 (784/28=28), TN=4*8=32 (128/32=4), TK=8*9=72 (1152/72=16).
    L1  : 4*8 + 8*4 + 4*4*4 = 32 + 32 + 64 = 128 B   <= 512
    L2  : TM*TK=28*72=2016; TK*TN=72*32=2304; 4*TM*TN=4*28*32=3584
          jumlah 7904 B / 1024 = 7,71875 KB            <= 128
    PE  : 16*16 = 256                                  <= 1024
    Area: P=256 -> 256*0,0008=0,2048; 256*(512/1024)*0,004=0,512; 128*0,002=0,256
          jumlah 0,9728 * 1,15 = 1,11872 mm2           <= 5,0
    """
    base: dict[str, Any] = dict(
        tm1=4, tn1=4, tk1=8, tm2=7, tn2=8, tk2=9,
        loop_order="MNK", px=16, py=16, b_l1=512, b_l2=128,
    )  # fmt: skip
    base.update(over)
    return DesignConfig(**base)


@pytest.fixture
def checker(resnet: Workload, arch: ArchSpec) -> ConstraintChecker:
    return ConstraintChecker(resnet, arch)


def codes(ds: list[Any]) -> list[str]:
    return [d.code for d in ds]


# ------------------------------------------------------------------ dasar
def test_base_config_is_valid(checker: ConstraintChecker) -> None:
    assert checker.check(cfg()) == []
    assert checker.area_mm2(cfg()) == pytest.approx(1.11872)


# ------------------------------------------------- FACTOR_DIVISIBILITY_ERROR
def test_factor_divisibility_single_dimension(checker: ConstraintChecker) -> None:
    # tm1=5, tm2=3 -> TM=15; 784 = 52*15 + 4 -> tidak habis dibagi.
    # Ukuran terlapis = ceil(784/15)*15 = 53*15 = 795 ; kapasitas = 784
    # excess = 795/784 - 1 = 11/784.
    # Kendala lain tetap lolos: L1 = 5*8+8*4+4*5*4 = 40+32+80 = 152 <= 512;
    # L2 = (15*72 + 72*32 + 4*15*32)/1024 = (1080+2304+1920)/1024 = 5,18 KB <= 128.
    ds = checker.check(cfg(tm1=5, tm2=3))
    assert codes(ds) == ["FACTOR_DIVISIBILITY_ERROR"]
    d = ds[0]
    assert d.level == "FACTORS"
    assert d.tensor is None
    assert d.required == 795.0
    assert d.capacity == 784.0
    assert d.unit == "elements"
    assert d.excess_ratio == pytest.approx(11 / 784)
    assert d.breakdown is None
    assert d.raw_message is not None and "TM=15" in d.raw_message and "M=784" in d.raw_message


def test_factor_divisibility_reports_each_failing_dimension(checker: ConstraintChecker) -> None:
    # TM=15 (lihat atas) dan TN = 3*8 = 24: 128 = 5*24 + 8 -> ceil(128/24)=6 -> 144.
    # excess N = 144/128 - 1 = 0,125. TK=72 habis dibagi 1152 -> tidak dilaporkan.
    ds = checker.check(cfg(tm1=5, tm2=3, tn1=3, tn2=8))
    factor = [d for d in ds if d.code == "FACTOR_DIVISIBILITY_ERROR"]
    assert len(factor) == 2
    assert factor[0].excess_ratio == pytest.approx(11 / 784)
    assert factor[1].required == 144.0 and factor[1].capacity == 128.0
    assert factor[1].excess_ratio == pytest.approx(0.125)


def test_factor_tile_larger_than_dimension(checker: ConstraintChecker) -> None:
    # TN = 4*64 = 256 > N=128: ceil(128/256)=1 -> terlapis 256; excess = 256/128-1 = 1,0.
    ds = [d for d in checker.check(cfg(tn2=64)) if d.code == "FACTOR_DIVISIBILITY_ERROR"]
    assert len(ds) == 1
    assert ds[0].required == 256.0 and ds[0].excess_ratio == pytest.approx(1.0)


def test_exact_divisor_is_not_a_factor_error(checker: ConstraintChecker) -> None:
    # TM = 784 = M tepat -> valid secara pembagian (tm1=4, tm2=196).
    assert "FACTOR_DIVISIBILITY_ERROR" not in codes(checker.check(cfg(tm2=196)))


# -------------------------------------------------------------- PE_ARRAY_EXCEEDED
def test_pe_array_exceeded(checker: ConstraintChecker) -> None:
    # (64,32): P = 2048 > 1024 -> excess = 2048/1024 - 1 = 1,0.
    # Agar hanya PE yang melanggar: b_l1=64, b_l2=32, tile L1 kecil.
    # tm1=2,tn1=2,tk1=4 : L1 = 2*4 + 4*2 + 4*2*2 = 8+8+16 = 32 <= 64.
    # tm2=14,tn2=16,tk2=18 -> TM=28,TN=32,TK=72 (sama dengan dasar): L2 = 7,71875 KB <= 32.
    # Area = 1,15*[2048*0,0008 + 2048*(64/1024)*0,004 + 32*0,002]
    #      = 1,15*[1,6384 + 0,512 + 0,064] = 1,15*2,2144 = 2,54656 <= 5.
    c = cfg(tm1=2, tn1=2, tk1=4, tm2=14, tn2=16, tk2=18, px=64, py=32, b_l1=64, b_l2=32)
    ds = checker.check(c)
    assert codes(ds) == ["PE_ARRAY_EXCEEDED"]
    d = ds[0]
    assert d.level == "PE_ARRAY"
    assert d.tensor is None and d.breakdown is None
    assert (d.required, d.capacity, d.unit) == (2048.0, 1024.0, "PE")
    assert d.excess_ratio == pytest.approx(1.0)
    assert checker.area_mm2(c) == pytest.approx(2.54656)


def test_pe_array_boundary_exactly_1024_is_valid(checker: ConstraintChecker) -> None:
    # (32,32): P = 1024 == batas -> valid. Area = 1,15*[0,8192 + 0,256 + 0,064] = 1,31008 <= 5.
    c = cfg(tm1=2, tn1=2, tk1=4, tm2=14, tn2=16, tk2=18, px=32, py=32, b_l1=64, b_l2=32)
    assert checker.check(c) == []


# ---------------------------------------------------------------- L1_RF_OVERFLOW
def test_l1_overflow_dominant_tensor_c(checker: ConstraintChecker) -> None:
    # Dasar dengan b_l1=64: kebutuhan 128 B (A=32, B=32, C=64) > 64 -> excess = 128/64 - 1 = 1,0.
    # Penyumbang terbesar = C (64). Area = 1,15*[0,2048 + 256*(64/1024)*0,004 + 0,256]
    # = 1,15*(0,2048+0,064+0,256) = 0,60352 <= 5 -> hanya L1 yang melanggar.
    ds = checker.check(cfg(b_l1=64))
    assert codes(ds) == ["L1_RF_OVERFLOW"]
    d = ds[0]
    assert d.level == "L1_RF"
    assert d.tensor == "C"
    assert (d.required, d.capacity, d.unit) == (128.0, 64.0, "B")
    assert d.excess_ratio == pytest.approx(1.0)
    assert d.breakdown == {"A": 32.0, "B": 32.0, "C": 64.0}


def test_l1_overflow_dominant_tensor_a(checker: ConstraintChecker) -> None:
    # tm1=16, tn1=1, tk1=16: A = 16*16 = 256; B = 16*1 = 16; C = 4*16*1 = 64 -> total 336.
    # b_l1=256 -> excess = 336/256 - 1 = 80/256 = 0,3125 ; penyumbang terbesar A.
    # tm2=1 (TM=16, 784=49*16), tn2=32 (TN=32), tk2=3 (TK=48, 1152=24*48).
    # L2 = (16*48 + 48*32 + 4*16*32)/1024 = (768+1536+2048)/1024 = 4,25 KB <= 128.
    # Area = 1,15*[0,2048 + 256*(256/1024)*0,004 + 0,256] = 1,15*0,7168 = 0,82432 <= 5.
    c = cfg(tm1=16, tn1=1, tk1=16, tm2=1, tn2=32, tk2=3, b_l1=256)
    ds = checker.check(c)
    assert codes(ds) == ["L1_RF_OVERFLOW"]
    d = ds[0]
    assert d.tensor == "A"
    assert (d.required, d.capacity) == (336.0, 256.0)
    assert d.excess_ratio == pytest.approx(0.3125)
    assert d.breakdown == {"A": 256.0, "B": 16.0, "C": 64.0}


def test_l1_boundary_required_equals_capacity_is_valid(checker: ConstraintChecker) -> None:
    # Kebutuhan dasar = 128 B; b_l1 = 128 -> sama persis -> valid.
    assert checker.check(cfg(b_l1=128)) == []


def test_l1_uses_precision_from_arch(resnet: Workload, arch: ArchSpec) -> None:
    # Output 2 B (bukan 4): C = 2*4*4 = 32 -> total 32+32+32 = 96 B.
    a2 = arch.model_copy(
        update={"precision_bytes": arch.precision_bytes.model_copy(update={"output": 2})}
    )
    ds = ConstraintChecker(resnet, a2).check(cfg(b_l1=64))
    assert (ds[0].required, ds[0].breakdown) == (96.0, {"A": 32.0, "B": 32.0, "C": 32.0})


# -------------------------------------------------------------- L2_SRAM_OVERFLOW
def test_l2_overflow(checker: ConstraintChecker) -> None:
    # TM=4*196=784, TN=4*32=128, TK=8*144=1152 (semua habis membagi).
    # A = TM*TK = 784*1152 = 903168 B = 882 KB
    # B = TK*TN = 1152*128 = 147456 B = 144 KB
    # C = 4*TM*TN = 4*784*128 = 401408 B = 392 KB     total = 1418 KB
    # b_l2 = 1024 -> excess = 1418/1024 - 1 = 394/1024 = 0,384765625 ; terbesar A.
    # L1 dasar 128 <= 512. Area = 1,15*[0,2048 + 0,512 + 1024*0,002] = 1,15*2,7648 = 3,17952 <= 5.
    c = cfg(tm2=196, tn2=32, tk2=144, b_l2=1024)
    ds = checker.check(c)
    assert codes(ds) == ["L2_SRAM_OVERFLOW"]
    d = ds[0]
    assert d.level == "L2_SRAM"
    assert d.tensor == "A"
    assert (d.required, d.capacity, d.unit) == (1418.0, 1024.0, "KB")
    assert d.excess_ratio == pytest.approx(394 / 1024)
    assert d.breakdown == {"A": 882.0, "B": 144.0, "C": 392.0}
    assert checker.area_mm2(c) == pytest.approx(3.17952)


def test_l2_boundary_required_equals_capacity_is_valid(arch: ArchSpec) -> None:
    # Workload kubus 32: TM=TN=TK=32 (tm1=tn1=tk1=1, tm2=tn2=tk2=32).
    # L2 = (32*32 + 32*32 + 4*32*32)/1024 = 6144/1024 = 6,0 KB.
    # b_l2=6 -> sama persis -> valid ; b_l2=5 -> excess = 6/5 - 1 = 0,2, terbesar C (4 KB).
    # (b_l2 bukan anggota domain arsitektur; checker tidak memeriksa domain.)
    cube = Workload(id="cube32", M=32, N=32, K=32)
    ck = ConstraintChecker(cube, arch)
    base = dict(tm1=1, tn1=1, tk1=1, tm2=32, tn2=32, tk2=32, px=8, py=8, b_l1=64)
    assert ck.check(cfg(**base, b_l2=6)) == []
    ds = ck.check(cfg(**base, b_l2=5))
    assert codes(ds) == ["L2_SRAM_OVERFLOW"]
    assert (ds[0].required, ds[0].capacity) == (6.0, 5.0)
    assert ds[0].excess_ratio == pytest.approx(0.2)
    assert ds[0].tensor == "C"
    assert ds[0].breakdown == {"A": 1.0, "B": 1.0, "C": 4.0}


# ------------------------------------------------------------ AREA_BUDGET_EXCEEDED
def test_area_budget_exceeded(checker: ConstraintChecker) -> None:
    # (32,32) P=1024 (tepat batas PE), b_l1=2048, b_l2=1024, tile dasar
    # (L1 128 <= 2048, L2 7,7 <= 1024) -> hanya area yang melanggar.
    # Area = 1,15*[1024*0,0008 + 1024*(2048/1024)*0,004 + 1024*0,002]
    #      = 1,15*[0,8192 + 8,192 + 2,048] = 1,15*11,0592 = 12,71808 mm2
    # excess = 12,71808/5 - 1 = 1,543616.
    c = cfg(px=32, py=32, b_l1=2048, b_l2=1024)
    ds = checker.check(c)
    assert codes(ds) == ["AREA_BUDGET_EXCEEDED"]
    d = ds[0]
    assert d.level == "AREA"
    assert d.tensor is None and d.breakdown is None
    assert d.unit == "mm2"
    assert d.required == pytest.approx(12.71808)
    assert d.capacity == 5.0
    assert d.excess_ratio == pytest.approx(1.543616)
    assert checker.area_mm2(c) == pytest.approx(12.71808)


def test_area_boundary_equal_to_budget_is_valid(resnet: Workload, arch: ArchSpec) -> None:
    c = cfg()
    a_cfg = ConstraintChecker(resnet, arch).area_mm2(c)

    def with_budget(limit: float) -> ArchSpec:
        return arch.model_copy(
            update={"area": arch.area.model_copy(update={"a_max_mm2": limit})}
        )

    assert ConstraintChecker(resnet, with_budget(a_cfg)).check(c) == []  # A == A_max -> valid
    ds = ConstraintChecker(resnet, with_budget(a_cfg * 0.999)).check(c)
    assert codes(ds) == ["AREA_BUDGET_EXCEEDED"]


def test_area_does_not_depend_on_tiles_or_loop_order(checker: ConstraintChecker) -> None:
    a = checker.area_mm2(cfg())
    assert checker.area_mm2(cfg(tm1=2, tm2=14, loop_order="KNM")) == pytest.approx(a)


# ------------------------------------------------------------- banyak pelanggaran
def test_multiple_violations_all_reported_in_fixed_order(checker: ConstraintChecker) -> None:
    # tm1=16,tn1=8,tk1=64, tm2=48,tn2=16,tk2=18, (64,32), b_l1=1024, b_l2=32.
    # TM=16*48=768 (784 = 1*768 + 16 -> tidak habis), TN=8*16=128 ok, TK=64*18=1152 ok.
    #  FACTOR: ceil(784/768)=2 -> 1536 ; excess = 1536/784 - 1 = 752/784 = 47/49
    #  PE    : 2048 vs 1024 -> excess 1,0
    #  L1    : A=16*64=1024, B=64*8=512, C=4*16*8=512 -> 2048 vs b_l1=1024
    #          -> excess 1,0 ; A terbesar
    #  L2    : A=768*1152=884736 B=864 KB ; B=1152*128=147456 B=144 KB ;
    #          C=4*768*128=393216 B=384 KB ; total 1392 KB vs 32
    #          -> excess 1392/32 - 1 = 42,5 ; A terbesar
    #  AREA  : 1,15*[2048*0,0008 + 2048*(1024/1024)*0,004 + 32*0,002]
    #          = 1,15*[1,6384 + 8,192 + 0,064] = 1,15*9,8944 = 11,37856 ; excess = 11,37856/5 - 1
    c = cfg(tm1=16, tn1=8, tk1=64, tm2=48, tn2=16, tk2=18, px=64, py=32, b_l1=1024, b_l2=32)
    ds = checker.check(c)
    assert codes(ds) == [
        "FACTOR_DIVISIBILITY_ERROR",
        "PE_ARRAY_EXCEEDED",
        "L1_RF_OVERFLOW",
        "L2_SRAM_OVERFLOW",
        "AREA_BUDGET_EXCEEDED",
    ]
    ex = [d.excess_ratio for d in ds]
    assert ex[0] == pytest.approx(47 / 49)
    assert ex[1] == pytest.approx(1.0)
    assert ex[2] == pytest.approx(1.0)
    assert ex[3] == pytest.approx(42.5)
    assert ex[4] == pytest.approx(11.37856 / 5 - 1)
    assert ds[2].tensor == "A" and ds[3].tensor == "A"
    assert ds[3].breakdown == {"A": 864.0, "B": 144.0, "C": 384.0}
    total = 47 / 49 + 1.0 + 1.0 + 42.5 + (11.37856 / 5 - 1)
    assert violation_severity(ds) == pytest.approx(total)


def test_diagnostics_form_a_valid_eval_result(checker: ConstraintChecker) -> None:
    ds = checker.check(cfg(b_l1=64))
    r = EvalResult(
        valid=False,
        diagnostics=ds,
        violation_severity=violation_severity(ds),
        backend="fake",
        eval_time_s=0.0,
    )
    assert r.edp is None and r.violation_severity == pytest.approx(1.0)
