"""Kontrak bersama (brief §7). Milik bersama; ubah lewat PR berdua.

Modul murni: tanpa I/O dan tanpa global state.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, Self, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, model_validator

LoopOrder = Literal["MNK", "MKN", "NMK", "NKM", "KMN", "KNM"]
DiagCode = Literal[
    "FACTOR_DIVISIBILITY_ERROR",
    "PE_ARRAY_EXCEEDED",
    "L1_RF_OVERFLOW",
    "L2_SRAM_OVERFLOW",
    "AREA_BUDGET_EXCEEDED",
    "TIMELOOP_MAPPING_REJECTED",
]
DiagLevel = Literal["L1_RF", "L2_SRAM", "PE_ARRAY", "AREA", "FACTORS", "TIMELOOP"]
Stage = Literal["init", "llm", "bo", "random"]
CandidateSource = Literal["random", "llm", "gp", "fallback_random"]

_CODE_TO_LEVEL: dict[str, str] = {
    "FACTOR_DIVISIBILITY_ERROR": "FACTORS",
    "PE_ARRAY_EXCEEDED": "PE_ARRAY",
    "L1_RF_OVERFLOW": "L1_RF",
    "L2_SRAM_OVERFLOW": "L2_SRAM",
    "AREA_BUDGET_EXCEEDED": "AREA",
    "TIMELOOP_MAPPING_REJECTED": "TIMELOOP",
}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


# --------------------------------------------------------------------- konfigurasi
class DesignConfig(_Frozen):
    """11 parameter desain. Urutan field = urutan kunci JSON kanonik."""

    tm1: int = Field(gt=0)
    tn1: int = Field(gt=0)
    tk1: int = Field(gt=0)
    tm2: int = Field(gt=0)
    tn2: int = Field(gt=0)
    tk2: int = Field(gt=0)
    loop_order: LoopOrder
    px: int = Field(gt=0)
    py: int = Field(gt=0)
    b_l1: int = Field(gt=0)
    b_l2: int = Field(gt=0)

    def to_json(self) -> str:
        """JSON kanonik: kunci berurutan tetap, tanpa spasi."""
        return json.dumps(self.model_dump(), separators=(",", ":"), ensure_ascii=True)

    @classmethod
    def from_json(cls, text: str) -> Self:
        return cls.model_validate_json(text)

    def config_hash(self) -> str:
        return hashlib.sha256(self.to_json().encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ workload / arsitektur
class Workload(_Frozen):
    id: str
    M: int = Field(gt=0)
    N: int = Field(gt=0)
    K: int = Field(gt=0)
    description: str | None = None


class PrecisionBytes(_Frozen):
    input: int = Field(gt=0)
    weight: int = Field(gt=0)
    output: int = Field(gt=0)


class AreaSpec(_Frozen):
    a_max_mm2: float = Field(gt=0)
    overhead_factor: float = Field(gt=0)
    pe_mm2: float = Field(gt=0)
    rf_mm2_per_kb_per_pe: float = Field(gt=0)
    sram_mm2_per_kb: float = Field(gt=0)


class AnalyticalSpec(_Frozen):
    """Koefisien analytical_v2 (asumsi model, brief §5)."""

    dram_pj_per_byte: float = Field(gt=0)
    sram_pj_per_byte_ref: float = Field(gt=0)
    sram_ref_kb: float = Field(gt=0)
    rf_pj_per_access_ref: float = Field(gt=0)
    rf_ref_bytes: float = Field(gt=0)
    rf_accesses_per_mac: float = Field(gt=0)
    mac_pj: float = Field(gt=0)
    sram_bytes_per_cycle: float = Field(gt=0)
    dram_bytes_per_cycle: float = Field(gt=0)


class ArchSpec(_Frozen):
    name: str
    precision_bytes: PrecisionBytes
    pe_array_options: list[tuple[int, int]]
    pe_max: int = Field(gt=0)
    b_l1_options: list[int]
    b_l2_options: list[int]
    loop_orders: list[LoopOrder]
    area: AreaSpec
    analytical: AnalyticalSpec


# ------------------------------------------------------------------------ diagnosis
class Diagnostic(_Frozen):
    code: DiagCode
    level: DiagLevel
    tensor: Literal["A", "B", "C"] | None = None
    required: float | None = None
    capacity: float | None = None
    unit: str | None = None
    excess_ratio: float | None = None
    breakdown: dict[str, float] | None = None
    raw_message: str | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if _CODE_TO_LEVEL[self.code] != self.level:
            raise ValueError(f"level {self.level} tidak cocok dengan code {self.code}")
        if self.code == "TIMELOOP_MAPPING_REJECTED":
            return self
        if (
            self.required is None
            or self.capacity is None
            or self.unit is None
            or self.excess_ratio is None
        ):
            raise ValueError("required, capacity, unit, excess_ratio wajib diisi")
        if self.capacity <= 0:
            raise ValueError("capacity harus > 0")
        expected = self.required / self.capacity - 1.0
        if not math.isclose(self.excess_ratio, expected, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"excess_ratio {self.excess_ratio} != required/capacity-1 ({expected})"
            )
        return self


def violation_severity(diagnostics: Sequence[Diagnostic]) -> float:
    """Σ excess_ratio; diagnosis tanpa angka (TIMELOOP) menyumbang 0."""
    return float(sum(d.excess_ratio or 0.0 for d in diagnostics))


class EvalResult(_Frozen):
    valid: bool
    diagnostics: list[Diagnostic]
    violation_severity: float = Field(ge=0)
    energy_uj: float | None = None
    latency_cycles: float | None = None
    area_mm2: float | None = None
    edp: float | None = None
    backend: str
    eval_time_s: float = Field(ge=0)

    @model_validator(mode="after")
    def _invariants(self) -> Self:
        if self.valid:
            if self.diagnostics:
                raise ValueError("valid=True tetapi diagnostics tidak kosong")
            if self.edp is None:
                raise ValueError("valid=True tetapi edp kosong")
        elif self.edp is not None:
            raise ValueError("valid=False tetapi edp terisi")
        expected = violation_severity(self.diagnostics)
        if not math.isclose(self.violation_severity, expected, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError(
                f"violation_severity {self.violation_severity} != Σ excess_ratio ({expected})"
            )
        return self


# ------------------------------------------------------------------------- proposal
class Proposal(_Frozen):
    cfg: DesignConfig
    stage: Stage
    candidate_source: CandidateSource
    is_repair: bool = False
    parent_iter: int | None = Field(default=None, ge=1)
    predicted_log_edp: float | None = None
    predicted_p_valid: float | None = None
    surrogate_trained: bool = False
    llm_meta: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _repair_has_parent(self) -> Self:
        if self.is_repair and self.parent_iter is None:
            raise ValueError("is_repair=True memerlukan parent_iter")
        return self


# ------------------------------------------------------------------------ run state
@dataclass(frozen=True)
class Step:
    iter: int  # mulai dari 1
    proposal: Proposal
    result: EvalResult


class RunState:
    """Riwayat satu run. Tanpa I/O; tanpa duplikat konfigurasi."""

    def __init__(self) -> None:
        self._history: list[Step] = []
        self._tried: set[str] = set()

    @property
    def history(self) -> tuple[Step, ...]:
        return tuple(self._history)

    @property
    def tried_hashes(self) -> frozenset[str]:
        return frozenset(self._tried)

    def add(self, proposal: Proposal, result: EvalResult) -> Step:
        h = proposal.cfg.config_hash()
        if h in self._tried:
            raise ValueError(f"konfigurasi duplikat: {h}")
        step = Step(iter=len(self._history) + 1, proposal=proposal, result=result)
        self._history.append(step)
        self._tried.add(h)
        return step

    def top_valid(self, n: int = 5) -> list[Step]:
        """n evaluasi valid terbaik (EDP naik; seri dipecah oleh iter)."""
        valid = [s for s in self._history if s.result.valid]
        valid.sort(key=lambda s: (s.result.edp if s.result.edp is not None else math.inf, s.iter))
        return valid[:n]

    def recent_invalid(self, n: int = 5) -> list[Step]:
        """n evaluasi invalid terakhir, urut kronologis (lama → baru)."""
        invalid = [s for s in self._history if not s.result.valid]
        return invalid[-n:] if n > 0 else []

    @property
    def y_worst(self) -> float | None:
        """log10 EDP valid terburuk; None bila belum ada titik valid."""
        edps = [s.result.edp for s in self._history if s.result.valid and s.result.edp is not None]
        return math.log10(max(edps)) if edps else None


# ---------------------------------------------------------------------------- protocol
class LLMResponse(_Frozen):
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float | None = None


@runtime_checkable
class Evaluator(Protocol):
    name: str

    def evaluate(self, cfg: DesignConfig) -> EvalResult: ...


@runtime_checkable
class LLMClient(Protocol):
    is_scripted: bool

    def complete(self, prompt: str, temperature: float) -> LLMResponse: ...


@runtime_checkable
class Optimizer(Protocol):
    def propose(self, state: RunState, it: int) -> Proposal: ...
