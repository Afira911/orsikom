"""Tes M1: kontrak bersama (brief §7)."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import pytest
from pydantic import ValidationError

from cfbo.contracts import (
    DesignConfig,
    Diagnostic,
    EvalResult,
    Proposal,
    RunState,
    violation_severity,
)

CANON_KEYS = [
    "tm1", "tn1", "tk1", "tm2", "tn2", "tk2",
    "loop_order", "px", "py", "b_l1", "b_l2",
]  # fmt: skip


def make_cfg(**over: Any) -> DesignConfig:
    base: dict[str, Any] = dict(
        tm1=4, tn1=2, tk1=8, tm2=2, tn2=4, tk2=3,
        loop_order="MNK", px=16, py=16, b_l1=512, b_l2=128,
    )  # fmt: skip
    base.update(over)
    return DesignConfig(**base)


def make_diag(**over: Any) -> Diagnostic:
    base: dict[str, Any] = dict(
        code="L1_RF_OVERFLOW", level="L1_RF", tensor="C",
        required=150.0, capacity=100.0, unit="B",
        excess_ratio=0.5, breakdown={"A": 20.0, "B": 30.0, "C": 100.0},
        raw_message=None,
    )  # fmt: skip
    base.update(over)
    return Diagnostic(**base)


def make_valid(edp: float = 100.0, **over: Any) -> EvalResult:
    base: dict[str, Any] = dict(
        valid=True, diagnostics=[], violation_severity=0.0,
        energy_uj=10.0, latency_cycles=10.0, area_mm2=2.0,
        edp=edp, backend="fake", eval_time_s=0.0,
    )  # fmt: skip
    base.update(over)
    return EvalResult(**base)


def make_invalid(excess: float = 0.5, **over: Any) -> EvalResult:
    d = make_diag(required=100.0 * (1 + excess), excess_ratio=excess)
    base: dict[str, Any] = dict(
        valid=False, diagnostics=[d], violation_severity=excess,
        energy_uj=None, latency_cycles=None, area_mm2=None,
        edp=None, backend="fake", eval_time_s=0.0,
    )  # fmt: skip
    base.update(over)
    return EvalResult(**base)


def make_proposal(cfg: DesignConfig | None = None, **over: Any) -> Proposal:
    base: dict[str, Any] = dict(
        cfg=cfg or make_cfg(), stage="init", candidate_source="random",
        is_repair=False, parent_iter=None, predicted_log_edp=None,
        predicted_p_valid=None, surrogate_trained=False, llm_meta=None,
    )  # fmt: skip
    base.update(over)
    return Proposal(**base)


# ---------------------------------------------------------------- DesignConfig
def test_canonical_json_fixed_order_no_spaces() -> None:
    cfg = make_cfg()
    expected = (
        '{"tm1":4,"tn1":2,"tk1":8,"tm2":2,"tn2":4,"tk2":3,'
        '"loop_order":"MNK","px":16,"py":16,"b_l1":512,"b_l2":128}'
    )
    assert cfg.to_json() == expected
    assert list(json.loads(cfg.to_json()).keys()) == CANON_KEYS


def test_json_roundtrip() -> None:
    cfg = make_cfg(loop_order="KNM", px=64, py=32)
    assert DesignConfig.from_json(cfg.to_json()) == cfg


def test_hash_is_sha256_of_canonical_json() -> None:
    cfg = make_cfg()
    assert cfg.config_hash() == hashlib.sha256(cfg.to_json().encode("utf-8")).hexdigest()
    assert len(cfg.config_hash()) == 64


def test_hash_stable_and_sensitive() -> None:
    a = make_cfg()
    b = make_cfg()
    assert a.config_hash() == b.config_hash()
    for field, new in [
        ("tm1", 8), ("tn1", 4), ("tk1", 16), ("tm2", 4), ("tn2", 8), ("tk2", 6),
        ("loop_order", "KNM"), ("px", 32), ("py", 32), ("b_l1", 1024), ("b_l2", 256),
    ]:  # fmt: skip
        assert make_cfg(**{field: new}).config_hash() != a.config_hash(), field


def test_hash_independent_of_kwarg_order() -> None:
    x = DesignConfig(
        b_l2=128, b_l1=512, py=16, px=16, loop_order="MNK",
        tk2=3, tn2=4, tm2=2, tk1=8, tn1=2, tm1=4,
    )  # fmt: skip
    assert x.config_hash() == make_cfg().config_hash()


def test_config_is_frozen() -> None:
    cfg = make_cfg()
    with pytest.raises(ValidationError):
        cfg.tm1 = 99  # type: ignore[misc]


@pytest.mark.parametrize(
    "bad",
    [
        dict(loop_order="XYZ"),
        dict(tm1=0),
        dict(tk2=-1),
        dict(px=0),
        dict(b_l1=0),
        dict(b_l2=-5),
    ],
)
def test_config_rejects_bad_values(bad: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_cfg(**bad)


def test_config_rejects_extra_and_missing_keys() -> None:
    with pytest.raises(ValidationError):
        DesignConfig.from_json(make_cfg().to_json().replace("}", ',"zzz":1}'))
    d = json.loads(make_cfg().to_json())
    del d["px"]
    with pytest.raises(ValidationError):
        DesignConfig.from_json(json.dumps(d))


# ------------------------------------------------------------------ Diagnostic
def test_diagnostic_roundtrip() -> None:
    d = make_diag()
    assert Diagnostic.model_validate_json(d.model_dump_json()) == d


@pytest.mark.parametrize(
    ("code", "level"),
    [
        ("FACTOR_DIVISIBILITY_ERROR", "FACTORS"),
        ("PE_ARRAY_EXCEEDED", "PE_ARRAY"),
        ("L1_RF_OVERFLOW", "L1_RF"),
        ("L2_SRAM_OVERFLOW", "L2_SRAM"),
        ("AREA_BUDGET_EXCEEDED", "AREA"),
    ],
)
def test_diagnostic_code_level_pairs(code: str, level: str) -> None:
    assert make_diag(code=code, level=level).level == level


def test_diagnostic_rejects_mismatched_level_and_unknown_code() -> None:
    with pytest.raises(ValidationError):
        make_diag(code="L1_RF_OVERFLOW", level="L2_SRAM")
    with pytest.raises(ValidationError):
        make_diag(code="NOPE")


def test_diagnostic_rejects_bad_tensor() -> None:
    with pytest.raises(ValidationError):
        make_diag(tensor="D")
    assert make_diag(tensor=None).tensor is None


def test_diagnostic_excess_ratio_must_match_required_over_capacity() -> None:
    with pytest.raises(ValidationError):
        make_diag(required=150.0, capacity=100.0, excess_ratio=0.9)


def test_timeloop_rejection_keeps_raw_message_without_numbers() -> None:
    d = Diagnostic(
        code="TIMELOOP_MAPPING_REJECTED", level="TIMELOOP", tensor=None,
        required=None, capacity=None, unit=None, excess_ratio=None,
        breakdown=None, raw_message="mapping rejected: ...",
    )  # fmt: skip
    assert d.raw_message == "mapping rejected: ..."
    assert violation_severity([d]) == 0.0


def test_non_timeloop_diagnostic_requires_numbers() -> None:
    with pytest.raises(ValidationError):
        make_diag(required=None)


def test_violation_severity_is_sum_of_excess() -> None:
    ds = [make_diag(required=150.0, excess_ratio=0.5), make_diag(required=300.0, excess_ratio=2.0)]
    assert violation_severity(ds) == pytest.approx(2.5)
    assert violation_severity([]) == 0.0


# ------------------------------------------------------------------ EvalResult
def test_eval_result_valid_ok_and_roundtrip() -> None:
    r = make_valid()
    assert EvalResult.model_validate_json(r.model_dump_json()) == r


def test_eval_result_invalid_ok_and_roundtrip() -> None:
    r = make_invalid()
    assert EvalResult.model_validate_json(r.model_dump_json()) == r
    assert r.edp is None


def test_valid_with_diagnostics_rejected() -> None:
    with pytest.raises(ValidationError):
        make_valid(diagnostics=[make_diag()])


def test_valid_without_edp_rejected() -> None:
    with pytest.raises(ValidationError):
        make_valid(edp=None)


def test_invalid_with_edp_rejected() -> None:
    with pytest.raises(ValidationError):
        make_invalid(edp=12.0)


def test_eval_result_severity_matches_diagnostics() -> None:
    with pytest.raises(ValidationError):
        make_invalid(excess=0.5, violation_severity=9.0)


# -------------------------------------------------------------------- Proposal
def test_proposal_roundtrip() -> None:
    p = make_proposal(stage="llm", candidate_source="llm", llm_meta={"model": "m"})
    assert Proposal.model_validate_json(p.model_dump_json()) == p


@pytest.mark.parametrize("stage", ["init", "llm", "bo", "random"])
def test_proposal_stage_values(stage: str) -> None:
    assert make_proposal(stage=stage).stage == stage


@pytest.mark.parametrize("src", ["random", "llm", "gp", "fallback_random"])
def test_proposal_source_values(src: str) -> None:
    assert make_proposal(candidate_source=src).candidate_source == src


def test_proposal_rejects_bad_enums() -> None:
    with pytest.raises(ValidationError):
        make_proposal(stage="warmup")
    with pytest.raises(ValidationError):
        make_proposal(candidate_source="heuristic")


def test_repair_requires_parent_iter() -> None:
    with pytest.raises(ValidationError):
        make_proposal(is_repair=True, parent_iter=None)
    assert make_proposal(is_repair=True, parent_iter=3).parent_iter == 3


# -------------------------------------------------------------------- RunState
def test_runstate_empty() -> None:
    s = RunState()
    assert len(s.history) == 0
    assert s.tried_hashes == set()
    assert s.top_valid(5) == []
    assert s.recent_invalid(5) == []
    assert s.y_worst is None


def test_runstate_add_assigns_iter_from_one_and_tracks_hashes() -> None:
    s = RunState()
    c1, c2 = make_cfg(), make_cfg(tm1=8)
    r1 = s.add(make_proposal(c1), make_valid(10.0))
    r2 = s.add(make_proposal(c2), make_invalid())
    assert (r1.iter, r2.iter) == (1, 2)
    assert s.tried_hashes == {c1.config_hash(), c2.config_hash()}
    assert len(s.history) == 2


def test_runstate_rejects_duplicate_config() -> None:
    s = RunState()
    s.add(make_proposal(make_cfg()), make_valid())
    with pytest.raises(ValueError):
        s.add(make_proposal(make_cfg()), make_valid())


def test_top_valid_sorted_by_edp_and_limited() -> None:
    s = RunState()
    edps = [50.0, 10.0, 300.0, 20.0, 5.0, 70.0, 1.0]
    for i, e in enumerate(edps):
        s.add(make_proposal(make_cfg(tm1=i + 1)), make_valid(e))
    s.add(make_proposal(make_cfg(tm1=99)), make_invalid())
    top = s.top_valid(5)
    assert [t.result.edp for t in top] == [1.0, 5.0, 10.0, 20.0, 50.0]
    assert len(s.top_valid(2)) == 2


def test_recent_invalid_last_n_chronological() -> None:
    s = RunState()
    for i in range(8):
        s.add(make_proposal(make_cfg(tm1=i + 1)), make_invalid(excess=0.1 * (i + 1)))
    s.add(make_proposal(make_cfg(tm1=50)), make_valid())
    rec = s.recent_invalid(5)
    assert [r.iter for r in rec] == [4, 5, 6, 7, 8]


def test_y_worst_is_log10_of_worst_valid_edp() -> None:
    s = RunState()
    s.add(make_proposal(make_cfg(tm1=1)), make_valid(100.0))
    s.add(make_proposal(make_cfg(tm1=2)), make_valid(10_000.0))
    s.add(make_proposal(make_cfg(tm1=3)), make_invalid())
    assert s.y_worst == pytest.approx(math.log10(10_000.0))
