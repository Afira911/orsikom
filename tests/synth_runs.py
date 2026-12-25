"""Pembangun run sintetis untuk tes analisis (M9).

Hasil tiap iterasi dikontrol penuh (valid/invalid, EDP, stage, repair), tetapi berkas ditulis
lewat `RunStore` dan `format_eval_row` sungguhan, sehingga lolos validator §7 yang sama dengan
run asli.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cfbo import BRIEF_VERSION
from cfbo.contracts import Diagnostic, EvalResult, Proposal, Step
from cfbo.space import DesignSpace
from cfbo.store import RunStore, format_eval_row

BACKEND = "analytical_v2"


@dataclass(frozen=True)
class Out:
    """Hasil satu iterasi. `edp=None` berarti invalid."""

    edp: float | None
    stage: str = "random"
    source: str = "random"
    repair: bool = False
    parent: int | None = None
    tokens: tuple[int, int] | None = None  # (prompt, completion)


def v(edp: float, **kw: Any) -> Out:
    return Out(edp=edp, **kw)


def bad(**kw: Any) -> Out:
    return Out(edp=None, **kw)


def run_id_for(exp_id: str, workload: str, method: str, seed: int) -> str:
    return f"{exp_id}/{workload}/{method}/seed_{seed}"


def _result(out: Out, backend: str) -> EvalResult:
    if out.edp is None:
        diag = Diagnostic(
            code="L1_RF_OVERFLOW",
            level="L1_RF",
            tensor="A",
            required=128.0,
            capacity=64.0,
            unit="B",
            excess_ratio=1.0,
            breakdown={"A": 64.0, "B": 32.0, "C": 32.0},
        )
        return EvalResult(
            valid=False, diagnostics=[diag], violation_severity=1.0, backend=backend,
            eval_time_s=0.0,
        )  # fmt: skip
    return EvalResult(
        valid=True, diagnostics=[], violation_severity=0.0, energy_uj=1.0, latency_cycles=1.0,
        area_mm2=1.0, edp=out.edp, backend=backend, eval_time_s=0.0,
    )  # fmt: skip


def meta_for(run_id: str, **over: Any) -> dict[str, Any]:
    exp_id, workload, method, seed_part = run_id.split("/")
    base: dict[str, Any] = {
        "brief_version": BRIEF_VERSION,
        "config_hash": "0" * 64,
        "git_commit": "abc123",
        "git_dirty": False,
        "exp_id": exp_id,
        "run_id": run_id,
        "method": method,
        "workload": workload,
        "seed": int(seed_part.removeprefix("seed_")),
        "budget": 10,
        "n_llm": None,
        "backend": BACKEND,
        "backend_version": "brief-3.0",
        "llm_model": None,
        "temperature": None,
        "thinking_level": None,
        "pool_size": None,
        "penalty_lambda": None,
        "ei_xi": None,
        "library_versions": {"numpy": "x"},
        "started_utc": "2026-12-20T00:00:00Z",
        "finished_utc": "2026-12-20T00:10:00Z",
        "status": "completed",
        "abort_reason": None,
        "fallback_count": 0,
        "convergence_warnings": 0,
        "n_evals_done": 10,
    }
    base.update(over)
    return base


def llm_entry(run_id: str, it: int) -> dict[str, Any]:
    return {
        "run_id": run_id, "iter": it, "attempt": 1, "mode": "EXPLORE", "prompt": "p",
        "response_raw": "{}", "parse_status": "json_error", "parsed_config": None,
        "model": "m", "temperature": 0.7, "prompt_tokens": 1, "completion_tokens": 1,
        "latency_s": 0.1, "timestamp_utc": "2026-12-20T00:00:00Z", "prompt_sha256": "1" * 64,
    }  # fmt: skip


def write_run(
    root: Path,
    space: DesignSpace,
    *,
    exp_id: str,
    workload: str,
    method: str,
    seed: int,
    outs: list[Out],
    backend: str = BACKEND,
    status: str = "completed",
    budget: int | None = None,
    meta_over_backend: str | None = None,
    **meta_over: Any,
) -> Path:
    """Tulis satu run lengkap di root/<exp>/<workload>/<method>/seed_<n>; kembalikan foldernya."""
    rid = run_id_for(exp_id, workload, method, seed)
    n = len(outs)
    fallbacks = sum(1 for o in outs if o.source == "fallback_random")
    kw: dict[str, Any] = {
        "budget": budget if budget is not None else n,
        "n_evals_done": n,
        "backend": meta_over_backend or backend,
        "status": status,
        "fallback_count": fallbacks,
        "finished_utc": "2026-12-20T00:10:00Z" if status == "completed" else None,
        "abort_reason": "boom" if status == "aborted" else None,
    }
    kw.update(meta_over)
    meta = meta_for(rid, **kw)
    store = RunStore(root / exp_id / workload / method / f"seed_{seed}")
    store.create(meta)
    cfgs = space.candidates(n, np.random.default_rng(seed * 1000 + len(method)))
    for i, (cfg, out) in enumerate(zip(cfgs, outs, strict=True), start=1):
        llm_meta = (
            {
                "llm_model": "m",
                "prompt_tokens": out.tokens[0],
                "completion_tokens": out.tokens[1],
                "llm_retries": 0,
            }
            if out.tokens
            else None
        )
        proposal = Proposal(
            cfg=cfg, stage=out.stage, candidate_source=out.source, is_repair=out.repair,
            parent_iter=out.parent, llm_meta=llm_meta,
        )  # fmt: skip
        step = Step(iter=i, proposal=proposal, result=_result(out, backend))
        store.append_eval(
            format_eval_row(
                run_id=rid, method=method, workload=workload, seed=seed, step=step,
                wall_time_s=0.1,
            )
        )  # fmt: skip
        if out.stage == "llm":
            store.append_llm_log(llm_entry(rid, i))
    return store.run_dir


# --- grid siap pakai --------------------------------------------------------------------
# Enam iterasi tiap run: iter 1-3 stage llm, iter 4-6 stage bo (kasus tangan di test_metrics).
def cf_run_a() -> list[Out]:
    t = (10, 5)
    return [
        bad(stage="llm", source="llm", tokens=t),
        bad(stage="llm", source="llm", repair=True, parent=1, tokens=t),
        v(1e9, stage="llm", source="llm", repair=True, parent=2, tokens=t),
        v(1e8, stage="bo", source="gp"),
        bad(stage="bo", source="gp"),
        v(2e8, stage="bo", source="gp"),
    ]


def cf_run_b() -> list[Out]:
    t = (10, 5)
    return [
        bad(stage="llm", source="llm", tokens=t),
        bad(stage="llm", source="llm", repair=True, parent=1, tokens=t),
        bad(stage="llm", source="fallback_random", tokens=t),
        bad(stage="bo", source="gp"),
        bad(stage="bo", source="gp"),
        bad(stage="bo", source="gp"),
    ]


def cf_run_c() -> list[Out]:
    t = (10, 5)
    return [
        v(1e10, stage="llm", source="llm", tokens=t),
        v(1e9, stage="llm", source="llm", tokens=t),
        v(1e9, stage="llm", source="llm", tokens=t),
        v(1e9, stage="bo", source="gp"),
        v(1e9, stage="bo", source="gp"),
        v(1e9, stage="bo", source="gp"),
    ]


def random_run_all_invalid() -> list[Out]:
    return [bad() for _ in range(6)]


def write_hand_grid(root: Path, space: DesignSpace, exp_id: str = "exp1") -> None:
    """Grid kecil dengan jawaban dihitung tangan (resnet: cf seed 1-3 + random seed 1)."""
    w = "resnet50_conv3x"
    for seed, outs in ((1, cf_run_a()), (2, cf_run_b()), (3, cf_run_c())):
        write_run(root, space, exp_id=exp_id, workload=w, method="cf_llm_bo", seed=seed, outs=outs)
    write_run(
        root, space, exp_id=exp_id, workload=w, method="random", seed=1,
        outs=random_run_all_invalid(),
    )  # fmt: skip
