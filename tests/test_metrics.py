"""Tes analysis/metrics.py (M9). Semua angka diharapkan dihitung tangan dari grid di synth_runs.

Grid (resnet, 6 iterasi/run; iter 1-3 stage llm, 4-6 stage bo):
- cf seed1 (A): 1 ✗ · 2 ✗ (repair←1) · 3 ✓1e9 (repair←2) · 4 ✓1e8 · 5 ✗ · 6 ✓2e8
- cf seed2 (B): semua ✗; iter2 repair←1; iter3 fallback_random
- cf seed3 (C): iter1 ✓1e10 · iter2..6 ✓1e9
- random seed1 (D): semua ✗
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cfbo.analysis.aggregate import aggregate
from cfbo.analysis.metrics import (
    MetricsError,
    Reference,
    best_so_far,
    convergence_curves,
    load_reference,
    run_metrics,
    summarize,
)
from cfbo.optimizers.base import METHOD_IDS
from cfbo.space import DesignSpace
from tests.synth_runs import v, write_hand_grid, write_run

W = "resnet50_conv3x"
REF = {W: Reference(workload=W, backend="analytical_v2", edp=1e7, label="exact")}


@pytest.fixture
def evals(tmp_path: Path, resnet, arch) -> pd.DataFrame:
    write_hand_grid(tmp_path, DesignSpace(resnet, arch))
    return aggregate(tmp_path, "exp1", strict=True).evals


@pytest.fixture
def runs(evals: pd.DataFrame) -> pd.DataFrame:
    return run_metrics(evals, REF).set_index("run_id")


def rid(method: str, seed: int) -> str:
    return f"exp1/{W}/{method}/seed_{seed}"


# ------------------------------------------------------------------------- per run
def test_run_metrics_has_one_row_per_run(evals: pd.DataFrame) -> None:
    df = run_metrics(evals, REF)
    assert len(df) == 4
    assert df["run_id"].is_unique


def test_vmr_and_counts(runs: pd.DataFrame) -> None:
    a, b, c = (runs.loc[rid("cf_llm_bo", s)] for s in (1, 2, 3))
    assert (a["n_evals"], a["n_valid"], a["vmr"]) == (6, 3, 0.5)
    assert (b["n_valid"], b["vmr"]) == (0, 0.0)
    assert (c["n_valid"], c["vmr"]) == (6, 1.0)


def test_best_edp_and_first_valid(runs: pd.DataFrame) -> None:
    a, b, c = (runs.loc[rid("cf_llm_bo", s)] for s in (1, 2, 3))
    assert a["best_edp"] == 1e8
    assert a["best_log10_edp"] == pytest.approx(8.0)
    assert a["first_valid_iter"] == 3
    assert math.isnan(b["best_edp"]) and math.isnan(b["best_log10_edp"])
    assert math.isnan(b["first_valid_iter"])
    assert c["best_edp"] == 1e9 and c["first_valid_iter"] == 1


def test_repair_rate_is_valid_over_attempts(runs: pd.DataFrame) -> None:
    a, b, c = (runs.loc[rid("cf_llm_bo", s)] for s in (1, 2, 3))
    assert (a["n_repair_attempts"], a["n_repair_valid"], a["repair_rate"]) == (2, 1, 0.5)
    assert (b["n_repair_attempts"], b["n_repair_valid"], b["repair_rate"]) == (1, 0, 0.0)
    assert c["n_repair_attempts"] == 0 and math.isnan(c["repair_rate"])  # tak terdefinisi


def test_fallback_and_tokens(runs: pd.DataFrame) -> None:
    assert runs.loc[rid("cf_llm_bo", 2), "n_fallback"] == 1
    assert runs.loc[rid("cf_llm_bo", 1), "n_fallback"] == 0
    assert runs.loc[rid("cf_llm_bo", 1), "prompt_tokens_total"] == 30
    assert runs.loc[rid("cf_llm_bo", 1), "completion_tokens_total"] == 15
    assert runs.loc[rid("random", 1), "prompt_tokens_total"] == 0


def test_bo_improved_flag(runs: pd.DataFrame) -> None:
    assert runs.loc[rid("cf_llm_bo", 1), "bo_improved"] == True  # noqa: E712  1e9 → 1e8
    assert runs.loc[rid("cf_llm_bo", 3), "bo_improved"] == False  # noqa: E712  tetap 1e9
    assert runs.loc[rid("cf_llm_bo", 2), "bo_improved"] == False  # noqa: E712  tak ada valid
    assert pd.isna(runs.loc[rid("random", 1), "bo_improved"])  # tak punya stage llm+bo


def test_gap_to_reference(runs: pd.DataFrame) -> None:
    a, c = runs.loc[rid("cf_llm_bo", 1)], runs.loc[rid("cf_llm_bo", 3)]
    assert a["gap_log10"] == pytest.approx(1.0)  # log10(1e8) - log10(1e7)
    assert a["gap_rel"] == pytest.approx(9.0)  # 1e8/1e7 - 1
    assert c["gap_log10"] == pytest.approx(2.0)
    assert math.isnan(runs.loc[rid("cf_llm_bo", 2), "gap_log10"])


def test_gap_is_nan_without_reference(evals: pd.DataFrame) -> None:
    df = run_metrics(evals, None)
    assert df["gap_log10"].isna().all() and df["gap_rel"].isna().all()


def test_gap_is_nan_when_backend_differs(evals: pd.DataFrame) -> None:
    other = {W: Reference(workload=W, backend="timeloop@x", edp=1e7, label="exact")}
    assert run_metrics(evals, other)["gap_log10"].isna().all()


def test_best_below_exhaustive_optimum_is_an_error(evals: pd.DataFrame) -> None:
    bogus = {W: Reference(workload=W, backend="analytical_v2", edp=1e9, label="exact")}
    with pytest.raises(MetricsError, match="di bawah optimum"):
        run_metrics(evals, bogus)


def test_best_below_best_known_reference_is_allowed(evals: pd.DataFrame) -> None:
    # label "best-known" bukan batas eksak; gap boleh negatif
    soft = {W: Reference(workload=W, backend="analytical_v2", edp=1e9, label="best-known")}
    gap = run_metrics(evals, soft).set_index("run_id").loc[rid("cf_llm_bo", 1), "gap_log10"]
    assert gap == pytest.approx(-1.0)


def test_run_with_mixed_backends_is_an_error(evals: pd.DataFrame) -> None:
    bad = evals.copy()
    bad.loc[bad.index[0], "backend"] = "other"
    with pytest.raises(MetricsError, match="backend"):
        run_metrics(bad, REF)


# --------------------------------------------------------------------- best-so-far
def test_best_so_far_per_run(evals: pd.DataFrame) -> None:
    bsf = best_so_far(evals)
    a = bsf[bsf["run_id"] == rid("cf_llm_bo", 1)].sort_values("iter")["best_log10_edp"]
    np.testing.assert_allclose(a.to_numpy(), [np.nan, np.nan, 9, 8, 8, 8], equal_nan=True)
    c = bsf[bsf["run_id"] == rid("cf_llm_bo", 3)].sort_values("iter")["best_log10_edp"]
    np.testing.assert_allclose(c.to_numpy(), [10, 9, 9, 9, 9, 9])


def test_best_so_far_is_monotone_nonincreasing(evals: pd.DataFrame) -> None:
    for _, g in best_so_far(evals).groupby("run_id"):
        y = g.sort_values("iter")["best_log10_edp"].dropna().to_numpy()
        assert (np.diff(y) <= 0).all()


# ------------------------------------------------------------------------- kurva
def test_convergence_curve_values(evals: pd.DataFrame) -> None:
    cur = convergence_curves(evals)
    cf = cur[cur["method"] == "cf_llm_bo"].set_index("iter")
    assert (cf["n_runs"] == 3).all()
    # iter 1: A,B tanpa titik valid; hanya C (10)
    assert cf.loc[1, "median"] == 10 and cf.loc[1, "n_no_valid"] == 2
    # iter 3: A=9, C=9, B kosong
    assert cf.loc[3, "median"] == 9 and cf.loc[3, "q25"] == 9 and cf.loc[3, "n_no_valid"] == 1
    # iter 4: A=8, C=9 → median 8.5, kuantil linear 8.25 / 8.75
    assert cf.loc[4, "median"] == pytest.approx(8.5)
    assert cf.loc[4, "q25"] == pytest.approx(8.25)
    assert cf.loc[4, "q75"] == pytest.approx(8.75)


def test_convergence_blank_when_no_run_has_valid_point(evals: pd.DataFrame) -> None:
    cur = convergence_curves(evals)
    rnd = cur[cur["method"] == "random"]
    assert len(rnd) == 6
    assert rnd["median"].isna().all()
    assert (rnd["n_no_valid"] == 1).all()


def test_convergence_covers_every_iteration_once(evals: pd.DataFrame) -> None:
    cur = convergence_curves(evals)
    assert not cur.duplicated(["workload", "method", "iter"]).any()
    assert sorted(cur["iter"].unique()) == list(range(1, 7))


# ---------------------------------------------------------------------- ringkasan
def test_summary_cf_row(runs: pd.DataFrame) -> None:
    s = summarize(runs.reset_index())
    row = s[(s["workload"] == W) & (s["method"] == "cf_llm_bo")].iloc[0]
    assert row["n_runs"] == 3 and row["n_runs_with_valid"] == 2
    assert row["vmr_median"] == 0.5
    assert row["vmr_q25"] == pytest.approx(0.25) and row["vmr_q75"] == pytest.approx(0.75)
    assert row["best_edp_median"] == pytest.approx(5.5e8)  # median{1e8, 1e9}
    assert row["best_edp_q25"] == pytest.approx(3.25e8)
    assert row["best_edp_q75"] == pytest.approx(7.75e8)
    assert row["best_log10_edp_median"] == pytest.approx(8.5)
    assert row["first_valid_iter_median"] == 2
    assert (row["repair_attempts"], row["repair_valid"]) == (3, 1)
    assert row["repair_rate_pooled"] == pytest.approx(1 / 3)
    assert row["fallback_total"] == 1
    assert row["gap_log10_median"] == pytest.approx(1.5)


def test_summary_method_without_any_valid_point(runs: pd.DataFrame) -> None:
    s = summarize(runs.reset_index())
    row = s[s["method"] == "random"].iloc[0]
    assert row["n_runs"] == 1 and row["n_runs_with_valid"] == 0
    assert row["vmr_median"] == 0.0
    assert math.isnan(row["best_edp_median"])
    assert math.isnan(row["repair_rate_pooled"])  # tak ada upaya repair


def test_summary_rows_follow_method_order(tmp_path: Path, resnet, arch) -> None:
    space = DesignSpace(resnet, arch)
    for m in ("cf_llm_bo", "random", "llm_only"):
        write_run(tmp_path, space, exp_id="e", workload=W, method=m, seed=1, outs=[v(1e9)])
    ev = aggregate(tmp_path, "e", strict=True).evals
    s = summarize(run_metrics(ev, None))
    order = sorted(METHOD_IDS, key=METHOD_IDS.__getitem__)
    assert s["method"].tolist() == [m for m in order if m in {"random", "llm_only", "cf_llm_bo"}]


# --------------------------------------------------------------------- referensi
def test_load_reference_reads_m3_json(tmp_path: Path) -> None:
    path = tmp_path / "reference_optimum.json"
    path.write_text(
        json.dumps(
            [
                {
                    "workload": W,
                    "backend": "analytical_v2",
                    "label": "exact",
                    "edp": 38308221.67375254,
                    "log10_edp": 7.583291991836847,
                    "arch_sha256": "ab",
                }  # fmt: skip
            ]
        )
    )
    ref = load_reference(path)
    assert ref[W].edp == 38308221.67375254
    assert ref[W].backend == "analytical_v2" and ref[W].label == "exact"


def test_load_reference_rejects_inconsistent_log10(tmp_path: Path) -> None:
    path = tmp_path / "r.json"
    path.write_text(
        json.dumps(
            [{"workload": W, "backend": "a", "label": "exact", "edp": 1e7, "log10_edp": 9.0}]
        )
    )
    with pytest.raises(MetricsError, match="log10"):
        load_reference(path)


def test_load_reference_rejects_duplicate_workload(tmp_path: Path) -> None:
    rec = {"workload": W, "backend": "a", "label": "exact", "edp": 1e7, "log10_edp": 7.0}
    path = tmp_path / "r.json"
    path.write_text(json.dumps([rec, rec]))
    with pytest.raises(MetricsError, match="ganda"):
        load_reference(path)


def test_real_reference_file_loads() -> None:
    ref = load_reference(Path(__file__).resolve().parents[1] / "results" / "reference_optimum.json")
    assert set(ref) == {"resnet50_conv3x", "bert_ffn"}
    assert all(r.label == "exact" and r.backend == "analytical_v2" for r in ref.values())


def test_vmr_llm_counts_only_llm_stage_rows(evals: pd.DataFrame) -> None:
    df = run_metrics(evals, REF).set_index("run_id")
    # A: tahap LLM 1 dari 3 valid; B: 0 dari 3 (termasuk fallback_random); C: 3 dari 3
    assert df.loc[rid("cf_llm_bo", 1), "vmr_llm"] == pytest.approx(1 / 3)
    assert df.loc[rid("cf_llm_bo", 2), "vmr_llm"] == 0.0
    assert df.loc[rid("cf_llm_bo", 3), "vmr_llm"] == 1.0
    assert math.isnan(df.loc[rid("random", 1), "vmr_llm"])  # tanpa tahap LLM: tak terdefinisi
    s = summarize(run_metrics(evals, REF)).set_index("method")
    assert s.loc["cf_llm_bo", "vmr_llm_median"] == pytest.approx(1 / 3)
