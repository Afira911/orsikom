"""Tes store.py (M5): skema evals.csv / llm_log.jsonl / meta.json, penulisan bertahap, validator."""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from cfbo import BRIEF_VERSION, store
from cfbo.contracts import DesignConfig, Proposal, RunState, Step
from cfbo.space import DesignSpace
from cfbo.store import (
    EVAL_COLUMNS,
    LLM_LOG_KEYS,
    META_KEYS,
    RunStore,
    StoreError,
    format_eval_row,
    parse_eval_row,
    validate_eval_row,
    validate_evals_rows,
    validate_llm_log_entry,
    validate_meta,
)
from tests.fakes import FakeEvaluator

RUN_ID = "exp1/resnet50_conv3x/random/seed_42"

# Urutan kolom persis sesuai brief §7.
BRIEF_COLUMNS = (
    "run_id,method,workload,seed,iter,stage,candidate_source,is_repair,parent_iter,config_json,"
    "valid,error_codes,energy_uj,latency_cycles,area_mm2,edp,log10_edp,violation_severity,"
    "diagnostics_json,surrogate_trained,predicted_log_edp,predicted_p_valid,backend,llm_model,"
    "prompt_tokens,completion_tokens,llm_retries,wall_time_s"
).split(",")


def _steps(space: DesignSpace, n: int, seed: int = 0, **proposal_kw: Any) -> list[Step]:
    """n langkah dari FakeEvaluator (sebagian valid, sebagian invalid dengan Diagnostic)."""
    rng = np.random.default_rng(seed)
    state = RunState()
    ev = FakeEvaluator()
    for cfg in space.candidates(n, rng):
        proposal = Proposal(cfg=cfg, stage="random", candidate_source="random", **proposal_kw)
        state.add(proposal, ev.evaluate(cfg))
    return list(state.history)


@pytest.fixture
def space(resnet, arch) -> DesignSpace:
    return DesignSpace(resnet, arch)


def _row(step: Step, wall: float = 0.25) -> dict[str, str]:
    return format_eval_row(
        run_id=RUN_ID, method="random", workload="resnet50_conv3x", seed=42, step=step,
        wall_time_s=wall,
    )  # fmt: skip


def _valid_and_invalid(space: DesignSpace) -> tuple[Step, Step]:
    steps = _steps(space, 40)
    valid = next(s for s in steps if s.result.valid)
    invalid = next(s for s in steps if not s.result.valid)
    return valid, invalid


def _meta(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "brief_version": BRIEF_VERSION,
        "config_hash": "0" * 64,
        "git_commit": "abc123",
        "git_dirty": False,
        "exp_id": "exp1",
        "run_id": RUN_ID,
        "method": "random",
        "workload": "resnet50_conv3x",
        "seed": 42,
        "budget": 10,
        "n_llm": None,
        "backend": "fake",
        "backend_version": None,
        "llm_model": None,
        "temperature": None,
        "thinking_level": None,
        "pool_size": None,
        "penalty_lambda": None,
        "ei_xi": None,
        "library_versions": {"numpy": "x"},
        "started_utc": "2026-12-19T00:00:00Z",
        "finished_utc": None,
        "status": "running",
        "abort_reason": None,
        "fallback_count": 0,
        "convergence_warnings": 0,
        "n_evals_done": 0,
    }
    base.update(over)
    return base


# ------------------------------------------------------------------------------- skema
def test_eval_columns_match_brief_order() -> None:
    assert list(EVAL_COLUMNS) == BRIEF_COLUMNS


def test_llm_log_keys_match_brief() -> None:
    expected = (
        "run_id,iter,attempt,mode,prompt,response_raw,parse_status,parsed_config,model,"
        "temperature,prompt_tokens,completion_tokens,latency_s,timestamp_utc,prompt_sha256"
    ).split(",")
    assert list(LLM_LOG_KEYS) == expected


def test_meta_keys_cover_brief_and_config_hash() -> None:
    brief = (
        "brief_version,git_commit,git_dirty,exp_id,run_id,method,workload,seed,budget,n_llm,"
        "backend,backend_version,llm_model,temperature,pool_size,penalty_lambda,ei_xi,"
        "library_versions,started_utc,finished_utc,status,abort_reason,fallback_count,"
        "convergence_warnings,n_evals_done"
    ).split(",")
    assert set(brief) <= set(META_KEYS)
    assert "config_hash" in META_KEYS


# ------------------------------------------------------------------ format dan round-trip
def test_format_valid_row_fields(space: DesignSpace) -> None:
    valid, _ = _valid_and_invalid(space)
    row = _row(valid)
    assert list(row) == BRIEF_COLUMNS
    assert row["valid"] == "True"
    assert row["iter"] == str(valid.iter)
    assert row["error_codes"] == ""
    assert row["diagnostics_json"] == ""
    assert row["edp"] == repr(valid.result.edp)
    assert math.isclose(float(row["log10_edp"]), math.log10(valid.result.edp or 1.0))
    assert row["config_json"] == valid.proposal.cfg.to_json()
    assert row["is_repair"] == "False"
    assert row["parent_iter"] == ""
    assert row["llm_model"] == row["prompt_tokens"] == row["llm_retries"] == ""
    assert row["wall_time_s"] == "0.25"
    validate_eval_row(row)


def test_format_invalid_row_fields(space: DesignSpace) -> None:
    _, invalid = _valid_and_invalid(space)
    row = _row(invalid)
    assert row["valid"] == "False"
    assert row["edp"] == "" and row["log10_edp"] == ""
    assert row["error_codes"] == "L1_RF_OVERFLOW"
    diags = json.loads(row["diagnostics_json"])
    assert diags[0]["code"] == "L1_RF_OVERFLOW" and diags[0]["level"] == "L1_RF"
    assert float(row["violation_severity"]) == invalid.result.violation_severity
    validate_eval_row(row)


def test_multiple_codes_joined_with_pipe(space: DesignSpace, arch) -> None:
    from cfbo.constraints import ConstraintChecker
    from cfbo.contracts import EvalResult, violation_severity

    checker = ConstraintChecker(space.workload, arch)
    cfg = DesignConfig(
        tm1=784, tn1=128, tk1=1152, tm2=1, tn2=1, tk2=1,
        loop_order="MNK", px=64, py=32, b_l1=64, b_l2=32,
    )  # fmt: skip
    diags = checker.check(cfg)
    assert len(diags) >= 2
    result = EvalResult(
        valid=False, diagnostics=diags, violation_severity=violation_severity(diags),
        backend="fake", eval_time_s=0.0,
    )  # fmt: skip
    step = Step(iter=1, proposal=Proposal(cfg=cfg, stage="random", candidate_source="random"),
                result=result)  # fmt: skip
    row = _row(step)
    assert row["error_codes"] == "|".join(d.code for d in diags)
    validate_eval_row(row)
    _, parsed = parse_eval_row(row)
    assert parsed.diagnostics == diags


def test_round_trip_proposal_and_result(space: DesignSpace) -> None:
    for step in _steps(space, 60):
        proposal, result = parse_eval_row(_row(step))
        assert proposal == step.proposal
        # eval_time_s tidak ada di evals.csv; sisanya harus identik.
        assert result.model_dump(exclude={"eval_time_s"}) == step.result.model_dump(
            exclude={"eval_time_s"}
        )


def test_round_trip_repair_and_predictions(space: DesignSpace) -> None:
    cfg = space.sample(np.random.default_rng(1))
    ev = FakeEvaluator()
    prop = Proposal(
        cfg=cfg, stage="llm", candidate_source="llm", is_repair=True, parent_iter=3,
        predicted_log_edp=7.25, predicted_p_valid=0.5, surrogate_trained=True,
    )  # fmt: skip
    step = Step(iter=4, proposal=prop, result=ev.evaluate(cfg))
    row = _row(step)
    assert row["is_repair"] == "True" and row["parent_iter"] == "3"
    assert row["predicted_log_edp"] == "7.25" and row["surrogate_trained"] == "True"
    parsed, _ = parse_eval_row(row)
    assert parsed == prop


def test_llm_meta_fills_llm_columns(space: DesignSpace) -> None:
    cfg = space.sample(np.random.default_rng(2))
    meta = {
        "llm_model": "gemini-x",
        "prompt_tokens": 120,
        "completion_tokens": 30,
        "llm_retries": 2,
    }
    prop = Proposal(cfg=cfg, stage="llm", candidate_source="llm", llm_meta=meta)
    step = Step(iter=1, proposal=prop, result=FakeEvaluator().evaluate(cfg))
    row = _row(step)
    assert row["llm_model"] == "gemini-x"
    assert (row["prompt_tokens"], row["completion_tokens"], row["llm_retries"]) == (
        "120",
        "30",
        "2",
    )
    validate_eval_row(row)
    parsed, _ = parse_eval_row(row)
    assert parsed.llm_meta == meta  # empat kolom LLM dapat dipulihkan saat resume


# ------------------------------------------------------------------------- validator baris
@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("iter", "0"),
        ("iter", "abc"),
        ("stage", "warmup"),
        ("candidate_source", "oracle"),
        ("is_repair", "yes"),
        ("valid", "maybe"),
        ("seed", "x"),
        ("surrogate_trained", ""),
        ("wall_time_s", "-1"),
        ("wall_time_s", ""),
        ("config_json", "{}"),
        ("run_id", "exp1/other_workload/random/seed_42"),
        ("run_id", "bad"),
    ],
)
def test_validator_rejects_bad_value(space: DesignSpace, column: str, value: str) -> None:
    valid, _ = _valid_and_invalid(space)
    row = _row(valid)
    row[column] = value
    with pytest.raises(StoreError):
        validate_eval_row(row)


def test_validator_rejects_noncanonical_config_json(space: DesignSpace) -> None:
    valid, _ = _valid_and_invalid(space)
    row = _row(valid)
    row["config_json"] = json.dumps(json.loads(row["config_json"]), indent=1)
    with pytest.raises(StoreError, match="kanonik"):
        validate_eval_row(row)


def test_validator_rejects_missing_or_extra_columns(space: DesignSpace) -> None:
    valid, _ = _valid_and_invalid(space)
    row = _row(valid)
    missing = dict(row)
    del missing["edp"]
    with pytest.raises(StoreError, match="kolom"):
        validate_eval_row(missing)
    extra = dict(row)
    extra["bonus"] = "1"
    with pytest.raises(StoreError, match="kolom"):
        validate_eval_row(extra)


def test_validator_valid_invariants(space: DesignSpace) -> None:
    valid, _ = _valid_and_invalid(space)
    for column, value in [("edp", ""), ("log10_edp", ""), ("error_codes", "L1_RF_OVERFLOW")]:
        row = _row(valid)
        row[column] = value
        with pytest.raises(StoreError):
            validate_eval_row(row)
    row = _row(valid)
    row["log10_edp"] = repr(float(row["log10_edp"]) + 0.5)
    with pytest.raises(StoreError, match="log10"):
        validate_eval_row(row)


def test_validator_invalid_invariants(space: DesignSpace) -> None:
    _, invalid = _valid_and_invalid(space)
    row = _row(invalid)
    row["edp"] = "10.0"
    with pytest.raises(StoreError):
        validate_eval_row(row)
    row = _row(invalid)
    row["error_codes"] = "PE_ARRAY_EXCEEDED"  # tidak cocok dengan diagnostics_json
    with pytest.raises(StoreError, match="error_codes"):
        validate_eval_row(row)
    row = _row(invalid)
    row["diagnostics_json"] = ""
    with pytest.raises(StoreError):
        validate_eval_row(row)
    row = _row(invalid)
    row["violation_severity"] = repr(float(row["violation_severity"]) + 1.0)
    with pytest.raises(StoreError, match="severity"):
        validate_eval_row(row)
    row = _row(invalid)
    row["diagnostics_json"] = "not json"
    with pytest.raises(StoreError):
        validate_eval_row(row)


def test_validator_repair_needs_parent_before_iter(space: DesignSpace) -> None:
    valid, _ = _valid_and_invalid(space)
    row = _row(valid)
    row["is_repair"] = "True"
    with pytest.raises(StoreError, match="parent_iter"):
        validate_eval_row(row)
    row["parent_iter"] = str(valid.iter)  # harus < iter
    with pytest.raises(StoreError, match="parent_iter"):
        validate_eval_row(row)


def test_rows_validator_contiguity_and_duplicates(space: DesignSpace) -> None:
    rows = [_row(s) for s in _steps(space, 6)]
    validate_evals_rows(rows)
    validate_evals_rows([])
    with pytest.raises(StoreError, match="iter"):
        validate_evals_rows([rows[0], rows[2]])
    dup = dict(rows[1])
    dup["iter"] = "3"
    with pytest.raises(StoreError, match="duplikat"):
        validate_evals_rows([rows[0], rows[1], dup])


# ----------------------------------------------------------------------------- RunStore
def test_store_create_and_append_incrementally(tmp_path: Path, space: DesignSpace) -> None:
    run_dir = tmp_path / "exp1" / "resnet50_conv3x" / "random" / "seed_42"
    st = RunStore(run_dir)
    assert not st.exists()
    st.create(_meta())
    assert st.exists()
    assert st.evals_path.read_text(encoding="utf-8").strip().split(",") == BRIEF_COLUMNS
    assert st.llm_log_path.exists() and st.llm_log_path.read_text(encoding="utf-8") == ""
    steps = _steps(space, 5)
    for i, s in enumerate(steps, start=1):
        st.append_eval(_row(s))
        assert len(st.read_evals()) == i  # terbaca segera setelah tiap append
    with st.evals_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["iter"] for r in rows] == ["1", "2", "3", "4", "5"]


def test_store_flushes_and_fsyncs_each_append(
    tmp_path: Path, space: DesignSpace, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = RunStore(tmp_path / "r")
    st.create(_meta())
    calls: list[int] = []
    real = os.fsync

    def spy(fd: int) -> None:
        calls.append(fd)
        real(fd)

    monkeypatch.setattr(store.os, "fsync", spy)
    for s in _steps(space, 3):
        before = len(calls)
        st.append_eval(_row(s))
        assert len(calls) > before


def test_store_append_rejects_invalid_row_and_writes_nothing(
    tmp_path: Path, space: DesignSpace
) -> None:
    st = RunStore(tmp_path / "r")
    st.create(_meta())
    row = _row(_steps(space, 1)[0])
    row["stage"] = "warmup"
    before = st.evals_path.read_bytes()
    with pytest.raises(StoreError):
        st.append_eval(row)
    assert st.evals_path.read_bytes() == before


def test_store_create_refuses_existing(tmp_path: Path) -> None:
    st = RunStore(tmp_path / "r")
    st.create(_meta())
    with pytest.raises(StoreError, match="sudah ada"):
        st.create(_meta())


def test_store_read_evals_rejects_torn_and_garbled_file(tmp_path: Path, space: DesignSpace) -> None:
    st = RunStore(tmp_path / "r")
    st.create(_meta())
    st.append_eval(_row(_steps(space, 1)[0]))
    with st.evals_path.open("a", encoding="utf-8") as f:
        f.write("exp1/resnet50_conv3x/random/seed_42,random,resnet50_conv3x,42,2,ran")  # terpotong
    with pytest.raises(StoreError):
        st.read_evals()


def test_meta_roundtrip_and_atomic_replace(tmp_path: Path) -> None:
    st = RunStore(tmp_path / "r")
    meta = _meta()
    st.create(meta)
    assert st.read_meta() == meta
    updated = _meta(n_evals_done=3)
    st.write_meta(updated)
    assert st.read_meta() == updated
    assert [p.name for p in st.run_dir.iterdir() if p.name.endswith(".tmp")] == []


def test_meta_validator() -> None:
    validate_meta(_meta())
    validate_meta(_meta(status="aborted", abort_reason="RuntimeError: x"))
    validate_meta(_meta(status="completed", finished_utc="2026-12-19T01:00:00Z", n_evals_done=10))
    bad_cases: list[dict[str, Any]] = [
        _meta(status="paused"),
        _meta(brief_version="2.0"),
        _meta(status="aborted", abort_reason=None),
        _meta(status="completed", finished_utc=None, n_evals_done=10),
        _meta(status="completed", finished_utc="2026-12-19T01:00:00Z", n_evals_done=9),
        _meta(n_evals_done=11),
        _meta(budget=0),
        _meta(fallback_count=-1),
    ]
    for bad in bad_cases:
        with pytest.raises(StoreError):
            validate_meta(bad)
    missing = _meta()
    del missing["seed"]
    with pytest.raises(StoreError, match="seed"):
        validate_meta(missing)
    extra = _meta(surprise=1)
    with pytest.raises(StoreError):
        validate_meta(extra)


# ---------------------------------------------------------------------------- llm_log
def _log_entry(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "run_id": RUN_ID,
        "iter": 1,
        "attempt": 1,
        "mode": "EXPLORE",
        "prompt": "p",
        "response_raw": '{"tm1":1}',
        "parse_status": "ok",
        "parsed_config": {"tm1": 1},
        "model": "gemini-x",
        "temperature": 0.7,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "latency_s": 0.5,
        "timestamp_utc": "2026-12-19T00:00:00Z",
        "prompt_sha256": "a" * 64,
    }
    base.update(over)
    return base


def test_llm_log_append_and_read(tmp_path: Path) -> None:
    st = RunStore(tmp_path / "r")
    st.create(_meta())
    e1 = _log_entry()
    e2 = _log_entry(attempt=2, parse_status="api_error", response_raw=None, parsed_config=None,
                    prompt_tokens=None, completion_tokens=None, latency_s=None)  # fmt: skip
    st.append_llm_log(e1)
    st.append_llm_log(e2)
    assert st.read_llm_log() == [e1, e2]
    lines = st.llm_log_path.read_text(encoding="utf-8").splitlines()
    assert list(json.loads(lines[0])) == list(LLM_LOG_KEYS)  # urutan kunci tetap


def test_llm_log_validator_rejects() -> None:
    validate_llm_log_entry(_log_entry())
    for bad in [
        _log_entry(parse_status="weird"),
        _log_entry(mode="THINK"),
        _log_entry(attempt=0),
        _log_entry(iter=0),
        _log_entry(prompt_sha256="xyz"),
        _log_entry(temperature="hot"),
        _log_entry(prompt=None),
    ]:
        with pytest.raises(StoreError):
            validate_llm_log_entry(bad)
    missing = _log_entry()
    del missing["model"]
    with pytest.raises(StoreError, match="model"):
        validate_llm_log_entry(missing)
    with pytest.raises(StoreError):
        validate_llm_log_entry(_log_entry(extra=1))


def test_llm_log_append_rejects_invalid_without_writing(tmp_path: Path) -> None:
    st = RunStore(tmp_path / "r")
    st.create(_meta())
    with pytest.raises(StoreError):
        st.append_llm_log(_log_entry(parse_status="weird"))
    assert st.llm_log_path.read_text(encoding="utf-8") == ""
