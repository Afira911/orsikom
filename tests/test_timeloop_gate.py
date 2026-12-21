"""Tes M4: pemeriksa kriteria gerbang Timeloop 2-5 (brief §5)."""

from __future__ import annotations

import json
from pathlib import Path

from cfbo.contracts import ArchSpec, DesignConfig, Workload
from cfbo.evaluators.timeloop_gate import (
    Criterion,
    check_criterion_2_3,
    check_criterion_4,
    check_criterion_5,
    pick_valid_candidates,
    render_report,
    verdict,
)
from tests.test_timeloop_evaluator import FakeDocker, make

FIX = Path(__file__).parent / "fixtures" / "timeloop_smoke"
CASES = {c["name"]: c for c in json.loads((FIX / "manifest.json").read_text())["cases"]}


def mix(order: str) -> DesignConfig:
    return DesignConfig(**CASES[f"case_mix_{order}"]["config"])


def test_pick_valid_candidates_are_valid_unique_and_deterministic(
    resnet: Workload, arch: ArchSpec
) -> None:
    from cfbo.constraints import ConstraintChecker

    a = pick_valid_candidates(resnet, arch, 20, seed=0)
    b = pick_valid_candidates(resnet, arch, 20, seed=0)
    assert a == b and len(a) == 20 and len({c.config_hash() for c in a}) == 20
    checker = ConstraintChecker(resnet, arch)
    assert all(checker.check(c) == [] for c in a)
    assert pick_valid_candidates(resnet, arch, 20, seed=1) != a


def test_criterion_5_passes_on_real_stats_of_six_orders(resnet, arch, tmp_path) -> None:
    ev = make(resnet, arch, tmp_path, FakeDocker(tmp_path, "/home/workspace/cfbo_eval"))
    c = check_criterion_5(ev, mix("MNK"))
    assert c.number == 5 and c.passed is True
    # tiga kelas akses berbeda (KMN=MKN, KNM=NKM, MNK=NMK), bukan enam
    assert "3 vektor akses berbeda dari 6 loop_order" in c.detail


def test_criterion_5_fails_when_orders_give_identical_accesses(resnet, arch, tmp_path) -> None:
    ev = make(resnet, arch, tmp_path, FakeDocker(tmp_path, "/home/workspace/cfbo_eval"))
    base = mix("MNK")
    c = check_criterion_5(ev, base, orders=("MNK", "NMK"))  # keduanya kelas K: akses identik
    assert c.passed is False


def test_criterion_4_identical_inputs_identical_outputs(resnet, arch, tmp_path) -> None:
    ev = make(resnet, arch, tmp_path, FakeDocker(tmp_path, "/home/workspace/cfbo_eval"))
    cfgs = [DesignConfig(**CASES["case_00_opt"]["config"]), mix("KMN")]
    c = check_criterion_4(ev, cfgs)
    assert c.number == 4 and c.passed is True


def test_criterion_2_3_on_evaluated_cases(resnet, arch, tmp_path) -> None:
    ev = make(resnet, arch, tmp_path, FakeDocker(tmp_path, "/home/workspace/cfbo_eval"))
    cfgs = [DesignConfig(**CASES[n]["config"]) for n in ("case_00_opt", "case_mix_MNK")]
    c2, c3 = check_criterion_2_3({"resnet50_conv3x": ev}, {"resnet50_conv3x": cfgs})
    assert (c2.number, c2.passed) == (2, True)
    assert (c3.number, c3.passed) == (3, True)
    assert "2/2" in c2.detail


def test_criterion_2_fails_and_keeps_raw_message_when_timeloop_rejects(
    resnet, arch, tmp_path
) -> None:
    d = FakeDocker(tmp_path, "/home/workspace/cfbo_eval", mode="rejected")
    ev = make(resnet, arch, tmp_path, d)
    cfgs = [DesignConfig(**CASES["case_00_opt"]["config"])]
    c2, c3 = check_criterion_2_3({"resnet50_conv3x": ev}, {"resnet50_conv3x": cfgs})
    assert c2.passed is False and "Mapping failed: demo" in c2.detail
    assert c3.passed is False  # tidak ada hasil yang bisa dibaca


def test_verdict_requires_all_criteria_including_manual_one() -> None:
    ok = [Criterion(n, f"k{n}", True, "") for n in (2, 3, 4, 5)]
    assert verdict(ok, criterion_1_ok=True) == "timeloop"
    assert verdict(ok, criterion_1_ok=False) == "analytical_v2"
    assert verdict(ok, criterion_1_ok=None) == "analytical_v2"  # belum dikonfirmasi = belum lulus
    bad = [*ok[:3], Criterion(5, "k5", False, "")]
    assert verdict(bad, criterion_1_ok=True) == "analytical_v2"


def test_report_lists_every_criterion_and_the_verdict() -> None:
    crits = [Criterion(n, f"kriteria {n}", n != 5, f"detail {n}") for n in (2, 3, 4, 5)]
    text = render_report(crits, criterion_1_ok=True)
    for n in (1, 2, 3, 4, 5):
        assert f"Kriteria {n}" in text
    assert "GAGAL" in text and "LULUS" in text
    assert "analytical_v2" in text.splitlines()[-1]
