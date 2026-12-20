"""Alur evaluasi bersama semua backend (brief §4-§5). Milik Orang 1.

ConstraintChecker adalah satu-satunya penentu validitas. Setiap backend hanya menghitung
PPA untuk config yang lolos checker; backend tidak pernah melihat config invalid. Dengan
begitu satu config tidak mungkin invalid karena alasan berbeda di backend berbeda.

Alur `CheckedEvaluator.evaluate`:
  1. checker.check(cfg) -> bila ada pelanggaran: hasil invalid dengan diagnosis checker;
  2. selain itu `_ppa(cfg)`; bila backend menolak pemetaan (MappingRejected) -> hasil invalid
     dengan diagnosis TIMELOOP_MAPPING_REJECTED (pesan mentah disimpan);
  3. selain itu hasil valid dengan PPA dari backend.
Kesalahan tak terduga di `_ppa` tidak ditelan.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import (
    ArchSpec,
    DesignConfig,
    Diagnostic,
    EvalResult,
    Evaluator,
    Workload,
    violation_severity,
)

__all__ = ["CheckedEvaluator", "Evaluator", "MappingRejected", "Ppa"]


class MappingRejected(Exception):
    """Backend menolak pemetaan yang lolos ConstraintChecker (mis. Timeloop)."""

    def __init__(self, raw_message: str) -> None:
        super().__init__(raw_message)
        self.raw_message = raw_message


@dataclass(frozen=True)
class Ppa:
    """Hasil PPA satu config valid. `area_mm2=None` berarti pakai area dari ConstraintChecker."""

    energy_uj: float
    latency_cycles: float
    area_mm2: float | None = None


class CheckedEvaluator(ABC):
    """Kerangka evaluator: checker lebih dulu, lalu PPA. Subkelas mengisi `name` dan `_ppa`."""

    name: str
    version: str | None = None

    def __init__(
        self,
        workload: Workload,
        arch: ArchSpec,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.workload = workload
        self.arch = arch
        self.checker = ConstraintChecker(workload, arch)
        self._clock = clock

    @abstractmethod
    def _ppa(self, cfg: DesignConfig) -> Ppa:
        """PPA untuk config yang SUDAH lolos checker. Boleh melempar MappingRejected."""

    def evaluate(self, cfg: DesignConfig) -> EvalResult:
        start = self._clock()
        diagnostics = self.checker.check(cfg)
        ppa: Ppa | None = None
        if not diagnostics:
            try:
                ppa = self._ppa(cfg)
            except MappingRejected as exc:
                diagnostics = [
                    Diagnostic(
                        code="TIMELOOP_MAPPING_REJECTED",
                        level="TIMELOOP",
                        raw_message=exc.raw_message,
                    )
                ]
            else:
                _validate_ppa(ppa)
        elapsed = self._clock() - start
        if ppa is None:
            return EvalResult(
                valid=False,
                diagnostics=diagnostics,
                violation_severity=violation_severity(diagnostics),
                backend=self.name,
                eval_time_s=elapsed,
            )
        area = ppa.area_mm2 if ppa.area_mm2 is not None else self.checker.area_mm2(cfg)
        return EvalResult(
            valid=True,
            diagnostics=[],
            violation_severity=0.0,
            energy_uj=ppa.energy_uj,
            latency_cycles=ppa.latency_cycles,
            area_mm2=area,
            edp=ppa.energy_uj * ppa.latency_cycles,
            backend=self.name,
            eval_time_s=elapsed,
        )


def _validate_ppa(ppa: Ppa) -> None:
    for label, value in (("energy_uj", ppa.energy_uj), ("latency_cycles", ppa.latency_cycles)):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"PPA tidak valid dari backend: {label}={value!r} (harus > 0, hingga)")
