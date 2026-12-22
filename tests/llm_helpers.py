"""Bahan bersama tes M7: konfigurasi tetap (literal) dan pembuat RunState dengan diagnosis nyata.

Konfigurasi ditulis literal (bukan diundi) agar snapshot prompt tidak berubah bila sampler
berubah. Diagnosis berasal dari `ConstraintChecker` sungguhan, jadi snapshot ikut menangkap
perubahan format diagnosis.
"""

from __future__ import annotations

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import (
    ArchSpec,
    DesignConfig,
    EvalResult,
    Proposal,
    RunState,
    Workload,
    violation_severity,
)

# resnet50_conv3x (M=784, N=128, K=1152): semua lolos checker.
VALID_JSON = [
    '{"tm1":2,"tn1":1,"tk1":1,"tm2":392,"tn2":8,"tk2":4,"loop_order":"NKM","px":16,"py":16,"b_l1":256,"b_l2":32}',
    '{"tm1":4,"tn1":8,"tk1":3,"tm2":2,"tn2":4,"tk2":96,"loop_order":"KMN","px":32,"py":16,"b_l1":256,"b_l2":128}',
    '{"tm1":1,"tn1":4,"tk1":2,"tm2":56,"tn2":1,"tk2":24,"loop_order":"MNK","px":16,"py":8,"b_l1":2048,"b_l2":256}',
    '{"tm1":1,"tn1":4,"tk1":3,"tm2":112,"tn2":8,"tk2":64,"loop_order":"NKM","px":16,"py":8,"b_l1":64,"b_l2":512}',
    '{"tm1":1,"tn1":1,"tk1":2,"tm2":49,"tn2":4,"tk2":12,"loop_order":"KNM","px":16,"py":16,"b_l1":2048,"b_l2":128}',
    '{"tm1":14,"tn1":1,"tk1":9,"tm2":1,"tn2":8,"tk2":4,"loop_order":"KNM","px":16,"py":8,"b_l1":1024,"b_l2":256}',
    '{"tm1":2,"tn1":1,"tk1":9,"tm2":1,"tn2":32,"tk2":1,"loop_order":"KNM","px":32,"py":16,"b_l1":256,"b_l2":64}',
]
VALID_EDP = [5.0e6, 3.2e6, 8.1e6, 2.4e6, 6.6e6, 4.4e6, 9.9e6]

# Semua ditolak checker; tiga pertama masing-masing punya satu atau lebih kode berbeda.
INVALID_JSON = [
    '{"tm1":7,"tn1":4,"tk1":1,"tm2":8,"tn2":16,"tk2":72,"loop_order":"KMN","px":32,"py":32,"b_l1":1024,"b_l2":1024}',
    '{"tm1":2,"tn1":1,"tk1":64,"tm2":196,"tn2":8,"tk2":9,"loop_order":"NKM","px":8,"py":8,"b_l1":128,"b_l2":32}',
    '{"tm1":1,"tn1":1,"tk1":36,"tm2":8,"tn2":32,"tk2":1,"loop_order":"NKM","px":32,"py":32,"b_l1":64,"b_l2":128}',
    '{"tm1":49,"tn1":1,"tk1":9,"tm2":1,"tn2":32,"tk2":32,"loop_order":"MKN","px":64,"py":32,"b_l1":128,"b_l2":1024}',
    '{"tm1":4,"tn1":1,"tk1":36,"tm2":14,"tn2":1,"tk2":16,"loop_order":"NKM","px":64,"py":32,"b_l1":256,"b_l2":256}',
    '{"tm1":784,"tn1":4,"tk1":48,"tm2":1,"tn2":2,"tk2":8,"loop_order":"NKM","px":32,"py":32,"b_l1":1024,"b_l2":128}',
]
# TM = 3*5 = 15 tidak membagi M = 784: hanya pelanggaran FACTORS (diagnosis dari checker).
FACTORS_JSON = (
    '{"tm1":3,"tn1":8,"tk1":16,"tm2":5,"tn2":4,"tk2":8,"loop_order":"MNK","px":16,"py":16,'
    '"b_l1":512,"b_l2":256}'
)


def cfg(text: str) -> DesignConfig:
    return DesignConfig.from_json(text)


def checker_for(workload: Workload, arch: ArchSpec) -> ConstraintChecker:
    return ConstraintChecker(workload, arch)


def result_for(checker: ConstraintChecker, config: DesignConfig, edp: float = 1.0e6) -> EvalResult:
    """Hasil evaluasi: invalid bila checker menolak (diagnosis nyata), selain itu valid."""
    diags = checker.check(config)
    if diags:
        return EvalResult(
            valid=False,
            diagnostics=diags,
            violation_severity=violation_severity(diags),
            backend="t",
            eval_time_s=0.0,
        )
    return EvalResult(
        valid=True,
        diagnostics=[],
        violation_severity=0.0,
        energy_uj=1.0,
        latency_cycles=edp,
        area_mm2=1.0,
        edp=edp,
        backend="t",
        eval_time_s=0.0,
    )


def build_state(
    checker: ConstraintChecker, items: list[tuple[str, float]], stage: str = "init"
) -> RunState:
    """State dari [(config_json, edp)]; edp diabaikan bila checker menolak config itu."""
    state = RunState()
    for text, edp in items:
        c = cfg(text)
        state.add(
            Proposal(cfg=c, stage=stage, candidate_source="random"),  # type: ignore[arg-type]
            result_for(checker, c, edp),
        )
    return state


def snapshot_items() -> list[tuple[str, float]]:
    """7 valid + 7 invalid, berselang-seling; invalid terakhir = FACTORS (config terakhir)."""
    items: list[tuple[str, float]] = []
    invalid = [*INVALID_JSON, FACTORS_JSON]
    for i, text in enumerate(VALID_JSON):
        items.append((text, VALID_EDP[i]))
        items.append((invalid[i], 0.0))
    return items
