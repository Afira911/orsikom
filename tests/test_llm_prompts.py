"""Tes llm/prompts.py (M7): empat prompt, snapshot, dan sifat "hanya diagnosis yang berbeda"."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from cfbo.contracts import ArchSpec, Diagnostic, RunState, Workload
from cfbo.llm.prompts import DIAGNOSIS_PREFIX, build_prompt, render_diagnosis
from cfbo.space import DesignSpace
from tests.llm_helpers import (
    FACTORS_JSON,
    INVALID_JSON,
    VALID_EDP,
    VALID_JSON,
    build_state,
    cfg,
    checker_for,
    snapshot_items,
)

SNAP = Path(__file__).parent / "snapshots"
FEEDBACK = "Reply was not valid JSON (Expecting value: line 1 column 1 (char 0))."


@pytest.fixture
def env(resnet: Workload, arch: ArchSpec):
    return DesignSpace(resnet, arch), checker_for(resnet, arch)


def _explore_state(env) -> RunState:
    return build_state(env[1], snapshot_items()[:-1])  # berakhir pada config valid


def _repair_state(env) -> RunState:
    return build_state(env[1], snapshot_items())  # berakhir pada FACTORS (invalid)


def strip_diagnosis(prompt: str) -> str:
    """Hapus baris diagnosis; sisanya harus sama persis dengan prompt tanpa diagnosis."""
    kept = [ln for ln in prompt.split("\n") if not ln.lstrip().startswith(DIAGNOSIS_PREFIX)]
    return "\n".join(kept)


def _check_snapshot(name: str, text: str) -> None:
    path = SNAP / f"{name}.txt"
    if os.environ.get("UPDATE_SNAPSHOTS") == "1":
        path.write_text(text, encoding="utf-8")
    assert path.exists(), (
        f"snapshot {path.name} belum ada; jalankan sekali dengan UPDATE_SNAPSHOTS=1"
    )
    assert text == path.read_text(encoding="utf-8"), (
        f"prompt berubah dari snapshot {path.name}; tinjau perubahannya, lalu perbarui dengan "
        "UPDATE_SNAPSHOTS=1 bila disengaja"
    )


# ------------------------------------------------------------------------------ snapshot
@pytest.mark.parametrize(
    ("name", "mode", "diag"),
    [
        ("prompt_explore_nofb", "EXPLORE", False),
        ("prompt_explore_cf", "EXPLORE", True),
        ("prompt_repair_nofb", "REPAIR", False),
        ("prompt_repair_cf", "REPAIR", True),
    ],
)
def test_prompt_snapshots(env, name: str, mode: str, diag: bool) -> None:
    state = _explore_state(env) if mode == "EXPLORE" else _repair_state(env)
    _check_snapshot(name, build_prompt(env[0], state, mode=mode, with_diagnosis=diag))


def test_retry_prompt_snapshot(env) -> None:
    text = build_prompt(
        env[0], _repair_state(env), mode="REPAIR", with_diagnosis=True, retry_feedback=FEEDBACK
    )
    _check_snapshot("prompt_repair_cf_retry", text)


# -------------------------------------------------- satu-satunya beda: baris diagnosis
@pytest.mark.parametrize("mode", ["EXPLORE", "REPAIR"])
@pytest.mark.parametrize("feedback", [None, FEEDBACK])
def test_cf_minus_diagnosis_lines_equals_nofb(env, mode: str, feedback: str | None) -> None:
    state = _explore_state(env) if mode == "EXPLORE" else _repair_state(env)
    cf = build_prompt(env[0], state, mode=mode, with_diagnosis=True, retry_feedback=feedback)
    nofb = build_prompt(env[0], state, mode=mode, with_diagnosis=False, retry_feedback=feedback)
    assert cf != nofb
    assert strip_diagnosis(cf) == nofb


def test_nofb_prompt_carries_no_diagnosis_information(env) -> None:
    for mode, state in (("EXPLORE", _explore_state(env)), ("REPAIR", _repair_state(env))):
        text = build_prompt(env[0], state, mode=mode, with_diagnosis=False)
        for forbidden in (
            "DIAGNOSIS",
            "OVERFLOW",
            "EXCEEDED",
            "FACTOR_DIVISIBILITY",
            "excess",
            "capacity",
            "does not divide",
        ):
            assert forbidden not in text, forbidden
        assert "INVALID" in text  # invalid hanya ditandai, tanpa alasan


def test_cf_prompt_has_diagnosis_for_every_shown_invalid_config(env) -> None:
    state = _explore_state(env)  # 6 invalid, 5 terakhir ditampilkan
    text = build_prompt(env[0], state, mode="EXPLORE", with_diagnosis=True)
    diag_lines = [ln for ln in text.split("\n") if ln.lstrip().startswith(DIAGNOSIS_PREFIX)]
    assert len(diag_lines) >= 5 + 1  # >= satu per invalid + satu baris legenda
    assert any("L1_RF_OVERFLOW" in ln for ln in diag_lines)
    assert any("required" in ln and "capacity" in ln for ln in diag_lines)


def test_factors_diagnosis_shows_the_brief_numbers(env) -> None:
    text = build_prompt(env[0], _repair_state(env), mode="REPAIR", with_diagnosis=True)
    line = next(ln for ln in text.split("\n") if "FACTOR_DIVISIBILITY_ERROR" in ln)
    assert "TM=15 does not divide M=784" in line
    assert "required 795" in line and "capacity 784" in line and "0.0140" in line


# ------------------------------------------------------------------------------ isi prompt
def test_prompt_contains_workload_domain_formulas_and_objective(env, arch: ArchSpec) -> None:
    space = env[0]
    text = build_prompt(space, _explore_state(env), mode="EXPLORE", with_diagnosis=False)
    assert space.describe() in text
    assert "energy-delay product" in text and "EDP" in text
    pr = arch.precision_bytes
    assert f"px*py <= {arch.pe_max}" in text
    assert f"{pr.input}*tm1*tk1 + {pr.weight}*tk1*tn1 + {pr.output}*tm1*tn1 <= b_l1" in text
    assert f"{pr.input}*TM*TK + {pr.weight}*TK*TN + {pr.output}*TM*TN" in text
    assert f"{arch.area.a_max_mm2:g} mm^2" in text
    assert f"{arch.area.overhead_factor:g}" in text and f"{arch.area.pe_mm2:g}" in text
    assert "TM divides M" in text
    for key in ("tm1", "tn1", "tk1", "tm2", "tn2", "tk2", "loop_order", "px", "py", "b_l1", "b_l2"):
        assert key in text
    assert "single JSON object" in text


def test_formulas_follow_the_arch_single_source(env, arch: ArchSpec) -> None:
    changed = arch.model_copy(update={"pe_max": 512})
    text = build_prompt(DesignSpace(env[0].workload, changed), RunState(), mode="EXPLORE",
                        with_diagnosis=False)  # fmt: skip
    assert "px*py <= 512" in text and "px*py <= 1024" not in text


def _section(text: str, start: str, end: str) -> str:
    return text.split(start, 1)[1].split(end, 1)[0]


def test_best_valid_section_has_top_five_by_ascending_edp(env) -> None:
    text = build_prompt(env[0], _explore_state(env), mode="EXPLORE", with_diagnosis=False)
    best = _section(text, "Best valid configurations", "Most recent invalid")
    ranked = sorted(range(7), key=lambda i: VALID_EDP[i])[:5]
    positions = [best.index(VALID_JSON[i]) for i in ranked]
    assert positions == sorted(positions)  # EDP terendah lebih dulu
    for i in range(7):
        assert (VALID_JSON[i] in best) == (i in ranked)
    assert "EDP=2.4e+06" in best


def test_recent_invalid_section_has_last_five_oldest_first(env) -> None:
    text = build_prompt(env[0], _explore_state(env), mode="EXPLORE", with_diagnosis=False)
    recent = _section(text, "Most recent invalid", "already evaluated")
    shown = INVALID_JSON[1:6]  # 6 invalid terjadi; yang pertama tidak tampil
    assert INVALID_JSON[0] not in recent
    assert [recent.index(j) for j in shown] == sorted(recent.index(j) for j in shown)
    assert all(j in recent for j in shown)


def test_all_evaluated_configs_are_listed_to_avoid_repeats(env) -> None:
    state = _explore_state(env)
    text = build_prompt(env[0], state, mode="EXPLORE", with_diagnosis=False)
    tried = text.split("already evaluated", 1)[1]
    for step in state.history:
        assert step.proposal.cfg.to_json() in tried
    assert "do not repeat" in text


def test_empty_history_prompt(env) -> None:
    text = build_prompt(env[0], RunState(), mode="EXPLORE", with_diagnosis=True)
    assert text.count("(none yet)") == 3  # terbaik, invalid terbaru, sudah dievaluasi
    diag_lines = [ln for ln in text.split("\n") if ln.lstrip().startswith(DIAGNOSIS_PREFIX)]
    assert len(diag_lines) == 1  # hanya baris legenda; belum ada diagnosis nyata
    nofb = build_prompt(env[0], RunState(), mode="EXPLORE", with_diagnosis=False)
    assert strip_diagnosis(text) == nofb


def test_repair_prompt_names_the_previous_invalid_proposal(env) -> None:
    text = build_prompt(env[0], _repair_state(env), mode="REPAIR", with_diagnosis=False)
    task = text.split("## Task")[1].split("## Answer format")[0]
    assert "previous proposal" in task and "INVALID" in task
    assert FACTORS_JSON in task


def test_explore_prompt_has_no_repair_section(env) -> None:
    text = build_prompt(env[0], _explore_state(env), mode="EXPLORE", with_diagnosis=True)
    assert "previous proposal" not in text.split("## Task")[1]


def test_repair_requires_the_last_step_to_be_invalid(env) -> None:
    with pytest.raises(ValueError, match="REPAIR"):
        build_prompt(env[0], _explore_state(env), mode="REPAIR", with_diagnosis=True)
    with pytest.raises(ValueError, match="REPAIR"):
        build_prompt(env[0], RunState(), mode="REPAIR", with_diagnosis=True)


def test_unknown_mode_is_rejected(env) -> None:
    with pytest.raises(ValueError, match="mode"):
        build_prompt(env[0], RunState(), mode="THINK", with_diagnosis=True)  # type: ignore[arg-type]


def test_prompt_is_deterministic(env) -> None:
    state = _repair_state(env)
    a = build_prompt(env[0], state, mode="REPAIR", with_diagnosis=True)
    assert a == build_prompt(env[0], state, mode="REPAIR", with_diagnosis=True)


# ------------------------------------------------------------------- retry feedback
def test_retry_feedback_is_appended_and_identical_for_both_arms(env) -> None:
    state = _repair_state(env)
    for diag in (False, True):
        base = build_prompt(env[0], state, mode="REPAIR", with_diagnosis=diag)
        retry = build_prompt(env[0], state, mode="REPAIR", with_diagnosis=diag,
                             retry_feedback=FEEDBACK)  # fmt: skip
        assert retry.startswith(base) and retry != base
        assert FEEDBACK in retry[len(base) :]
    nofb_tail = build_prompt(env[0], state, mode="REPAIR", with_diagnosis=False,
                             retry_feedback=FEEDBACK).split("## Correction needed")[1]  # fmt: skip
    cf_tail = build_prompt(env[0], state, mode="REPAIR", with_diagnosis=True,
                           retry_feedback=FEEDBACK).split("## Correction needed")[1]  # fmt: skip
    assert nofb_tail == cf_tail


# -------------------------------------------------------------------- render_diagnosis
def test_render_diagnosis_for_every_checker_code(env, resnet: Workload, arch: ArchSpec) -> None:
    checker = env[1]
    seen: set[str] = set()
    for text in (*INVALID_JSON, FACTORS_JSON):
        for d in checker.check(cfg(text)):
            line = render_diagnosis(d)
            assert line.startswith(DIAGNOSIS_PREFIX) and "\n" not in line
            assert d.code in line and d.level in line
            assert f"{d.excess_ratio:.4f}" in line
            assert f"{d.capacity:g}" in line and f"{d.required:g}" in line
            seen.add(d.code)
    assert seen == {
        "FACTOR_DIVISIBILITY_ERROR",
        "PE_ARRAY_EXCEEDED",
        "L1_RF_OVERFLOW",
        "L2_SRAM_OVERFLOW",
        "AREA_BUDGET_EXCEEDED",
    }


def test_render_diagnosis_includes_tensor_and_breakdown_when_present(env) -> None:
    d = next(d for d in env[1].check(cfg(INVALID_JSON[1])) if d.code == "L1_RF_OVERFLOW")
    assert d.tensor is not None and d.breakdown is not None
    line = render_diagnosis(d)
    assert f"tensor {d.tensor}" in line
    assert all(f"{k}=" in line for k in d.breakdown)


def test_render_diagnosis_timeloop_without_numbers() -> None:
    d = Diagnostic(
        code="TIMELOOP_MAPPING_REJECTED", level="TIMELOOP", raw_message="mapper failed: X"
    )
    line = render_diagnosis(d)
    assert "TIMELOOP_MAPPING_REJECTED" in line and "mapper failed: X" in line
    assert "None" not in line and "nan" not in line.lower()
