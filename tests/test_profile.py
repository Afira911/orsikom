"""Tes M3: profil ruang desain (brief §5, §8 M3)."""

from __future__ import annotations

import math
from typing import Any

import pytest

from cfbo.analysis.profile import (
    BRIEF_REFERENCE,
    deviations_from_brief,
    format_profile,
    profile_workload,
)
from cfbo.contracts import ArchSpec, Workload

CODES = [
    "FACTOR_DIVISIBILITY_ERROR",
    "PE_ARRAY_EXCEEDED",
    "L1_RF_OVERFLOW",
    "L2_SRAM_OVERFLOW",
    "AREA_BUDGET_EXCEEDED",
]


def test_profile_structure_and_internal_consistency(resnet: Workload, arch: ArchSpec) -> None:
    p = profile_workload(resnet, arch, n=2000, seed=0)
    assert p["workload"] == "resnet50_conv3x" and p["n"] == 2000 and p["seed"] == 0
    assert p["vmr"] == pytest.approx(p["n_valid"] / 2000)
    assert set(p["code_freq"]) == set(CODES)
    assert all(0.0 <= v <= 1.0 for v in p["code_freq"].values())
    assert p["area_active"] == p["code_freq"]["AREA_BUDGET_EXCEEDED"]
    # sampel dari DesignSpace selalu faktor-konsisten
    assert p["code_freq"]["FACTOR_DIVISIBILITY_ERROR"] == 0.0
    assert set(p["bound_share"]) == {"compute", "sram", "dram"}
    assert sum(p["bound_share"].values()) == pytest.approx(1.0)
    q = p["log10_edp"]
    assert q["min"] <= q["p25"] <= q["median"] <= q["p75"] <= q["max"]
    assert all(math.isfinite(v) for v in q.values())
    assert 0.0 <= p["loop_order_changes_edp"] <= 1.0


def test_profile_is_deterministic_per_seed(resnet: Workload, arch: ArchSpec) -> None:
    a = profile_workload(resnet, arch, n=500, seed=5)
    b = profile_workload(resnet, arch, n=500, seed=5)
    c = profile_workload(resnet, arch, n=500, seed=6)
    assert a == b
    assert a != c


def test_profile_is_close_to_brief_reference_on_a_small_sample(
    resnet: Workload, bert: Workload, arch: ArchSpec
) -> None:
    # Sampel kecil (n=3000): simpangan baku VMR ≈ 0,008 -> rentang longgar; pengecekan
    # ketat 40.000 sampel dilakukan scripts/profile_space.py dan dilaporkan di PROGRESS.md.
    p1 = profile_workload(resnet, arch, n=3000, seed=1)
    p2 = profile_workload(bert, arch, n=3000, seed=1)
    assert 0.20 < p1["vmr"] < 0.30
    assert 0.11 < p2["vmr"] < 0.21
    assert 0.14 < p1["area_active"] < 0.24 and 0.14 < p2["area_active"] < 0.24
    assert p1["loop_order_changes_edp"] > 0.9 and p2["loop_order_changes_edp"] > 0.9


def test_brief_reference_values() -> None:
    assert BRIEF_REFERENCE["resnet50_conv3x"]["vmr"] == 0.25
    assert BRIEF_REFERENCE["bert_ffn"]["vmr"] == 0.16
    assert BRIEF_REFERENCE["resnet50_conv3x"]["area_active"] == 0.19


def _fake_profile(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = dict(
        workload="resnet50_conv3x", vmr=0.25, area_active=0.19, loop_order_changes_edp=0.995
    )
    base.update(over)
    return base


def test_deviations_empty_when_within_two_points() -> None:
    assert deviations_from_brief(_fake_profile()) == []
    assert deviations_from_brief(_fake_profile(vmr=0.269, area_active=0.171)) == []


def test_deviations_flag_more_than_two_points() -> None:
    notes = deviations_from_brief(_fake_profile(vmr=0.28))
    assert len(notes) == 1 and "vmr" in notes[0]
    notes = deviations_from_brief(_fake_profile(area_active=0.10))
    assert len(notes) == 1 and "area" in notes[0]
    notes = deviations_from_brief(_fake_profile(loop_order_changes_edp=0.80))
    assert len(notes) == 1 and "loop_order" in notes[0]


def test_deviations_unknown_workload_is_not_flagged() -> None:
    assert deviations_from_brief(_fake_profile(workload="other")) == []


def test_format_profile_mentions_key_numbers(resnet: Workload, arch: ArchSpec) -> None:
    p = profile_workload(resnet, arch, n=300, seed=2)
    text = format_profile(p)
    assert "resnet50_conv3x" in text and "VMR" in text
    for code in CODES:
        assert code in text
