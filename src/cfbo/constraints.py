"""ConstraintChecker (brief §4). Milik Orang 1.

ConstraintChecker adalah SATU-SATUNYA penentu validitas untuk semua backend. Modul murni:
tanpa I/O dan tanpa global state.

Presisi dan batas dibaca dari ArchSpec (configs/arch.yaml); tidak ada angka tersembunyi.
"""

from __future__ import annotations

import math
from typing import Literal

from cfbo.contracts import ArchSpec, DesignConfig, Diagnostic, Workload

Tensor = Literal["A", "B", "C"]
_TENSORS: tuple[Tensor, ...] = ("A", "B", "C")


def _dominant(breakdown: dict[str, float]) -> Tensor:
    """Tensor penyumbang terbesar; bila seri, yang pertama menurut urutan A, B, C."""
    return max(_TENSORS, key=lambda t: breakdown[t])


class ConstraintChecker:
    def __init__(self, workload: Workload, arch: ArchSpec) -> None:
        self.workload = workload
        self.arch = arch

    # -------------------------------------------------------------------- area
    def area_mm2(self, cfg: DesignConfig) -> float:
        """A = overhead * [P*pe + P*(b_l1/1024)*rf + b_l2*sram], P = px*py."""
        ar = self.arch.area
        p = cfg.px * cfg.py
        core = (
            p * ar.pe_mm2
            + p * (cfg.b_l1 / 1024.0) * ar.rf_mm2_per_kb_per_pe
            + cfg.b_l2 * ar.sram_mm2_per_kb
        )
        return ar.overhead_factor * core

    # ------------------------------------------------------------------- check
    def check(self, cfg: DesignConfig) -> list[Diagnostic]:
        """Semua pelanggaran, urut tetap: FACTOR, PE, L1, L2, AREA. Daftar kosong = valid.

        Batas bersifat inklusif: required == capacity masih valid.
        """
        out: list[Diagnostic] = []
        out.extend(self._check_factors(cfg))
        pe = self._check_pe(cfg)
        if pe is not None:
            out.append(pe)
        l1 = self._check_l1(cfg)
        if l1 is not None:
            out.append(l1)
        l2 = self._check_l2(cfg)
        if l2 is not None:
            out.append(l2)
        area = self._check_area(cfg)
        if area is not None:
            out.append(area)
        return out

    # ------------------------------------------------------------ tiap kendala
    def _check_factors(self, cfg: DesignConfig) -> list[Diagnostic]:
        """Satu diagnosis per dimensi yang tile L2-nya tidak membagi dimensi itu.

        Besaran numerik (kebutuhan vs kapasitas, definisi M2): required = ukuran terlapis
        ceil(D/T)*T yang diperlukan agar tile T menutup D, capacity = D, unit "elements".
        Maka excess_ratio = ceil(D/T)*T/D - 1 > 0 tepat saat T tidak membagi D.
        Dimensi yang melanggar disebut di raw_message (mis. "TM=15 does not divide M=784").
        """
        w = self.workload
        checks = (
            ("M", w.M, cfg.tm1 * cfg.tm2),
            ("N", w.N, cfg.tn1 * cfg.tn2),
            ("K", w.K, cfg.tk1 * cfg.tk2),
        )
        out: list[Diagnostic] = []
        for name, dim, tile in checks:
            if dim % tile == 0:
                continue
            padded = math.ceil(dim / tile) * tile
            required, capacity = float(padded), float(dim)
            out.append(
                Diagnostic(
                    code="FACTOR_DIVISIBILITY_ERROR",
                    level="FACTORS",
                    tensor=None,
                    required=required,
                    capacity=capacity,
                    unit="elements",
                    excess_ratio=required / capacity - 1.0,
                    breakdown=None,
                    raw_message=f"T{name}={tile} does not divide {name}={dim}",
                )
            )
        return out

    def _check_pe(self, cfg: DesignConfig) -> Diagnostic | None:
        required = float(cfg.px * cfg.py)
        capacity = float(self.arch.pe_max)
        if required <= capacity:
            return None
        return Diagnostic(
            code="PE_ARRAY_EXCEEDED",
            level="PE_ARRAY",
            tensor=None,
            required=required,
            capacity=capacity,
            unit="PE",
            excess_ratio=required / capacity - 1.0,
            breakdown=None,
            raw_message=None,
        )

    def _check_l1(self, cfg: DesignConfig) -> Diagnostic | None:
        pr = self.arch.precision_bytes
        breakdown = {
            "A": float(cfg.tm1 * cfg.tk1 * pr.input),
            "B": float(cfg.tk1 * cfg.tn1 * pr.weight),
            "C": float(cfg.tm1 * cfg.tn1 * pr.output),
        }
        required = sum(breakdown.values())
        capacity = float(cfg.b_l1)
        if required <= capacity:
            return None
        return Diagnostic(
            code="L1_RF_OVERFLOW",
            level="L1_RF",
            tensor=_dominant(breakdown),
            required=required,
            capacity=capacity,
            unit="B",
            excess_ratio=required / capacity - 1.0,
            breakdown=breakdown,
            raw_message=None,
        )

    def _check_l2(self, cfg: DesignConfig) -> Diagnostic | None:
        pr = self.arch.precision_bytes
        tm, tn, tk = cfg.tm1 * cfg.tm2, cfg.tn1 * cfg.tn2, cfg.tk1 * cfg.tk2
        breakdown = {
            "A": tm * tk * pr.input / 1024.0,
            "B": tk * tn * pr.weight / 1024.0,
            "C": tm * tn * pr.output / 1024.0,
        }
        required = sum(breakdown.values())
        capacity = float(cfg.b_l2)
        if required <= capacity:
            return None
        return Diagnostic(
            code="L2_SRAM_OVERFLOW",
            level="L2_SRAM",
            tensor=_dominant(breakdown),
            required=required,
            capacity=capacity,
            unit="KB",
            excess_ratio=required / capacity - 1.0,
            breakdown=breakdown,
            raw_message=None,
        )

    def _check_area(self, cfg: DesignConfig) -> Diagnostic | None:
        required = self.area_mm2(cfg)
        capacity = self.arch.area.a_max_mm2
        if required <= capacity:
            return None
        return Diagnostic(
            code="AREA_BUDGET_EXCEEDED",
            level="AREA",
            tensor=None,
            required=required,
            capacity=capacity,
            unit="mm2",
            excess_ratio=required / capacity - 1.0,
            breakdown=None,
            raw_message=None,
        )
