"""Tes M4: penurunan pemetaan Timeloop dan pembuat YAML (brief §5, gerbang Timeloop).

Berkas emas `tests/fixtures/timeloop_smoke/case_*` adalah masukan yang SUDAH dijalankan di
Timeloop sungguhan (7 kasus, semua `ok`), jadi pembuat spec harus mereproduksinya persis.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cfbo.contracts import ArchSpec, DesignConfig, Workload
from cfbo.evaluators.timeloop_spec import (
    TimeloopMapping,
    derive_mapping,
    largest_divisor_le,
    write_case,
)
from cfbo.space import DesignSpace

FIX = Path(__file__).parent / "fixtures" / "timeloop_smoke"
MANIFEST = json.loads((FIX / "manifest.json").read_text())
CASES = MANIFEST["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_yaml_matches_golden_files(case: dict, resnet: Workload, tmp_path: Path) -> None:
    cfg = DesignConfig(**case["config"])
    write_case(tmp_path, resnet, cfg)
    for name in ("arch.yaml", "map.yaml", "prob.yaml"):
        assert (tmp_path / name).read_text() == (FIX / case["name"] / name).read_text(), name


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_mapping_matches_manifest(case: dict, resnet: Workload) -> None:
    m = derive_mapping(resnet, DesignConfig(**case["config"]))
    want = case["mapping"]
    assert (m.ux, m.uy) == (want["ux"], want["uy"])
    assert m.dram == want["dram"] and m.l2 == want["l2"] and m.l1 == want["l1"]


def test_largest_divisor_le() -> None:
    assert largest_divisor_le(28, 32) == 28  # tm2 <= px: seluruhnya
    assert largest_divisor_le(30, 8) == 6
    assert largest_divisor_le(7, 4) == 1
    assert largest_divisor_le(16, 8) == 8
    with pytest.raises(ValueError):
        largest_divisor_le(0, 8)


def test_spatial_differs_from_analytical_only_when_px_does_not_divide() -> None:
    """Timeloop butuh faktorisasi persis: ux = pembagi terbesar <= px, bukan min(px, tm2)."""
    for tm2 in (1, 6, 7, 12, 28, 30, 49):
        for px in (8, 16, 32, 64):
            ux = largest_divisor_le(tm2, px)
            assert tm2 % ux == 0 and ux <= px
            if tm2 <= px or tm2 % px == 0:
                assert ux == min(px, tm2)


@pytest.mark.parametrize("which", ["resnet", "bert"])
def test_factor_products_equal_dimensions_on_random_configs(
    which: str, resnet: Workload, bert: Workload, arch: ArchSpec
) -> None:
    w = resnet if which == "resnet" else bert
    space = DesignSpace(w, arch)
    rng = np.random.default_rng(7)
    for _ in range(300):
        cfg = space.sample(rng)
        m = derive_mapping(w, cfg)
        for d, size in (("M", w.M), ("N", w.N), ("K", w.K)):
            spatial = {"M": m.ux, "N": m.uy, "K": 1}[d]
            assert m.dram[d] * m.l2[d] * spatial * m.l1[d] == size
        assert m.ux <= cfg.px and m.uy <= cfg.py


def test_permutation_is_reverse_of_loop_order(resnet: Workload, tmp_path: Path) -> None:
    """Timeloop menulis permutasi dari DALAM ke LUAR; loop_order brief dari luar ke dalam."""
    cfg = DesignConfig(
        tm1=7, tn1=2, tk1=2, tm2=16, tn2=16, tk2=144,
        loop_order="KMN", px=8, py=8, b_l1=128, b_l2=64,
    )  # fmt: skip
    write_case(tmp_path, resnet, cfg)
    text = (tmp_path / "map.yaml").read_text()
    assert text.count("permutation: NMK") == 2  # DRAM dan GlobalBuffer
    assert isinstance(derive_mapping(resnet, cfg), TimeloopMapping)


def test_indivisible_tile_is_rejected_loudly(resnet: Workload) -> None:
    cfg = DesignConfig(
        tm1=5, tn1=4, tk1=1, tm2=3, tn2=32, tk2=1152,
        loop_order="MNK", px=8, py=8, b_l1=64, b_l2=256,
    )  # fmt: skip
    with pytest.raises(ValueError, match="tidak membagi"):
        derive_mapping(resnet, cfg)


def test_arch_depths_follow_b_l1_and_b_l2(resnet: Workload, tmp_path: Path) -> None:
    cfg = DesignConfig(
        tm1=2, tn1=4, tk1=1, tm2=28, tn2=32, tk2=1152,
        loop_order="MNK", px=32, py=32, b_l1=64, b_l2=256,
    )  # fmt: skip
    write_case(tmp_path, resnet, cfg)
    arch_txt = (tmp_path / "arch.yaml").read_text()
    assert f"depth: {256 * 1024 // 8}" in arch_txt  # GlobalBuffer: lebar 64 bit = 8 byte
    assert "depth: 64\n" in arch_txt  # RegisterFile: b_l1 byte
    assert math.prod((32, 32)) == 1024
