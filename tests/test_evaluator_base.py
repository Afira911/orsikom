"""Tes M3: alur bersama semua backend (brief §4): ConstraintChecker lebih dulu, lalu PPA."""

from __future__ import annotations

from typing import Any

import pytest

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import ArchSpec, DesignConfig, Evaluator, Workload
from cfbo.evaluators.base import CheckedEvaluator, MappingRejected, Ppa


def cfg(**over: Any) -> DesignConfig:
    """Konfigurasi dasar VALID untuk ResNet (lihat tests/test_constraints.py)."""
    base: dict[str, Any] = dict(
        tm1=4, tn1=4, tk1=8, tm2=7, tn2=8, tk2=9,
        loop_order="MNK", px=16, py=16, b_l1=512, b_l2=128,
    )  # fmt: skip
    base.update(over)
    return DesignConfig(**base)


class Spy(CheckedEvaluator):
    name = "spy"
    version = "test"

    def __init__(self, workload: Workload, arch: ArchSpec, ppa: Any = None, **kw: Any) -> None:
        super().__init__(workload, arch, **kw)
        self.calls = 0
        self._ppa_value = ppa if ppa is not None else Ppa(energy_uj=2.0, latency_cycles=3.0)

    def _ppa(self, cfg: DesignConfig) -> Ppa:
        self.calls += 1
        if isinstance(self._ppa_value, Exception):
            raise self._ppa_value
        return self._ppa_value  # type: ignore[no-any-return]


def test_invalid_config_never_reaches_backend(resnet: Workload, arch: ArchSpec) -> None:
    ev = Spy(resnet, arch)
    bad = cfg(tm1=5, tm2=3)  # TM=15 tidak membagi 784
    r = ev.evaluate(bad)
    assert ev.calls == 0
    assert not r.valid
    assert r.diagnostics == ConstraintChecker(resnet, arch).check(bad)
    assert [d.code for d in r.diagnostics] == ["FACTOR_DIVISIBILITY_ERROR"]
    assert r.violation_severity == pytest.approx(11 / 784)
    assert r.backend == "spy"
    assert (r.energy_uj, r.latency_cycles, r.area_mm2, r.edp) == (None, None, None, None)


def test_valid_config_calls_backend_once_and_fills_ppa(resnet: Workload, arch: ArchSpec) -> None:
    ev = Spy(resnet, arch)
    r = ev.evaluate(cfg())
    assert ev.calls == 1
    assert r.valid and r.diagnostics == [] and r.violation_severity == 0.0
    assert (r.energy_uj, r.latency_cycles) == (2.0, 3.0)
    assert r.edp == pytest.approx(6.0)
    assert r.area_mm2 == pytest.approx(1.11872)  # area dari ConstraintChecker (hitungan tangan M2)
    assert r.backend == "spy"


def test_backend_may_override_area(resnet: Workload, arch: ArchSpec) -> None:
    ev = Spy(resnet, arch, ppa=Ppa(energy_uj=2.0, latency_cycles=3.0, area_mm2=1.23))
    assert ev.evaluate(cfg()).area_mm2 == 1.23


def test_eval_time_comes_from_injected_clock(resnet: Workload, arch: ArchSpec) -> None:
    ticks = iter([10.0, 10.5])
    ev = Spy(resnet, arch, clock=lambda: next(ticks))
    assert ev.evaluate(cfg()).eval_time_s == pytest.approx(0.5)


def test_mapping_rejection_becomes_timeloop_diagnostic(resnet: Workload, arch: ArchSpec) -> None:
    ev = Spy(resnet, arch, ppa=MappingRejected("ERROR: mapping failed at level L1"))
    r = ev.evaluate(cfg())
    assert ev.calls == 1
    assert not r.valid and r.edp is None
    assert len(r.diagnostics) == 1
    d = r.diagnostics[0]
    assert (d.code, d.level) == ("TIMELOOP_MAPPING_REJECTED", "TIMELOOP")
    assert d.raw_message == "ERROR: mapping failed at level L1"  # pesan mentah disimpan apa adanya
    assert (d.required, d.capacity, d.excess_ratio) == (None, None, None)
    assert r.violation_severity == 0.0


def test_unexpected_backend_errors_are_not_swallowed(resnet: Workload, arch: ArchSpec) -> None:
    ev = Spy(resnet, arch, ppa=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        ev.evaluate(cfg())


@pytest.mark.parametrize(
    "bad",
    [
        Ppa(energy_uj=0.0, latency_cycles=1.0),
        Ppa(energy_uj=1.0, latency_cycles=-1.0),
        Ppa(energy_uj=float("nan"), latency_cycles=1.0),
        Ppa(energy_uj=1.0, latency_cycles=float("inf")),
    ],
)
def test_non_positive_or_non_finite_ppa_fails_loudly(
    resnet: Workload, arch: ArchSpec, bad: Ppa
) -> None:
    with pytest.raises(ValueError):
        Spy(resnet, arch, ppa=bad).evaluate(cfg())


def test_conforms_to_evaluator_protocol(resnet: Workload, arch: ArchSpec) -> None:
    ev = Spy(resnet, arch)
    assert isinstance(ev, Evaluator)
    assert ev.name == "spy"
