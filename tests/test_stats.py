"""Tes analysis/stats.py (M9): Wilcoxon signed-rank berpasangan per (workload, seed) + Holm."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from cfbo.analysis.stats import (
    Comparison,
    StatsError,
    compare,
    default_comparisons,
    holm,
    paired_wilcoxon,
)


def _series(values: list[float], seeds: list[int] | None = None, w: str = "w1") -> pd.Series:
    seeds = seeds if seeds is not None else list(range(len(values)))
    idx = pd.MultiIndex.from_tuples([(w, s) for s in seeds], names=["workload", "seed"])
    return pd.Series(values, index=idx, dtype=float)


# ---------------------------------------------------------------------------- Holm
def test_holm_known_example() -> None:
    # terurut: 0.01·3=0.03 ; 0.03·2=0.06 ; 0.04·1=0.04 → dibuat monoton: 0.06
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_holm_caps_at_one_and_keeps_order() -> None:
    out = holm([0.5, 0.9, 0.001])
    assert out == pytest.approx([1.0, 1.0, 0.003])


def test_holm_single_test_is_unchanged() -> None:
    assert holm([0.2]) == [0.2]


def test_holm_nan_is_excluded_from_family_size() -> None:
    out = holm([0.01, float("nan"), 0.02])
    assert out[0] == pytest.approx(0.02) and out[2] == pytest.approx(0.02)
    assert math.isnan(out[1])


def test_holm_adjusted_never_below_raw() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(size=25).tolist()
    assert all(a >= r - 1e-15 for a, r in zip(holm(p), p, strict=True))


def test_holm_rejects_out_of_range() -> None:
    with pytest.raises(StatsError):
        holm([0.5, 1.2])


# ------------------------------------------------------------------------ Wilcoxon
def test_wilcoxon_exact_p_for_unanimous_sign() -> None:
    a = _series([1, 2, 3, 4, 5, 6])
    b = _series([0, 0, 0, 0, 0, 0.5])  # selisih semua positif: W- = 0
    r = paired_wilcoxon(a, b)
    assert r.n_pairs == 6 and r.n_dropped == 0
    assert r.statistic == 0
    assert r.p_value == pytest.approx(2 / 2**6)  # dua sisi eksak = 0,03125
    assert r.median_a == 3.5 and r.median_diff == pytest.approx(3.5)


def test_wilcoxon_aligns_by_key_not_by_order() -> None:
    a = _series([1, 2, 3, 4, 5, 6], seeds=[1, 2, 3, 4, 5, 6])
    b = _series([0.5, 1.5, 2.5, 3.5, 4.5, 5.5], seeds=[1, 2, 3, 4, 5, 6])
    shuffled = b.iloc[[3, 0, 5, 1, 4, 2]]
    assert paired_wilcoxon(a, b) == paired_wilcoxon(a, shuffled)


def test_wilcoxon_drops_pairs_with_missing_values() -> None:
    a = _series([1, 2, 3, 4, 5, 6, np.nan, 8])
    b = _series([0, 0, 0, 0, 0, 0, 1, np.nan])
    r = paired_wilcoxon(a, b)
    assert r.n_pairs == 6 and r.n_dropped == 2


def test_wilcoxon_drops_unmatched_keys() -> None:
    a = _series([1, 2, 3, 4, 5, 6], seeds=[1, 2, 3, 4, 5, 6])
    b = _series([0, 0, 0, 0, 0], seeds=[1, 2, 3, 4, 7])
    r = paired_wilcoxon(a, b)
    assert r.n_pairs == 4 and r.n_dropped == 3  # seed 5,6 hanya di a; seed 7 hanya di b


def test_wilcoxon_all_equal_gives_p_one() -> None:
    a = _series([1, 2, 3, 4])
    r = paired_wilcoxon(a, a.copy())
    assert r.p_value == 1.0 and r.n_pairs == 4 and r.median_diff == 0


def test_wilcoxon_no_pairs_gives_nan() -> None:
    r = paired_wilcoxon(_series([np.nan, np.nan]), _series([1.0, 2.0]))
    assert r.n_pairs == 0 and math.isnan(r.p_value)


def test_wilcoxon_one_sided_alternative() -> None:
    a = _series([1, 2, 3, 4, 5, 6])
    b = _series([0, 0, 0, 0, 0, 0.5])
    less = paired_wilcoxon(a, b, alternative="less").p_value
    greater = paired_wilcoxon(a, b, alternative="greater").p_value
    # W+ = 21 adalah maksimum, jadi P(W+ <= 21) = 1
    assert greater == pytest.approx(1 / 2**6) and less == pytest.approx(1.0)


def test_wilcoxon_rejects_unknown_alternative() -> None:
    with pytest.raises(StatsError, match="alternative"):
        paired_wilcoxon(_series([1.0]), _series([2.0]), alternative="sideways")


# ----------------------------------------------------------------------- compare()
def _run_frame(per_method: dict[str, list[float]], metric: str = "best_log10_edp") -> pd.DataFrame:
    rows = []
    for m, vals in per_method.items():
        for i, val in enumerate(vals):
            rows.append(
                {"workload": "w1" if i % 2 == 0 else "w2", "seed": i // 2, "method": m,
                 metric: val}
            )  # fmt: skip
    return pd.DataFrame(rows)


def test_compare_uses_pairs_per_workload_and_seed() -> None:
    n = 10  # 2 workload x 5 seed
    df = _run_frame(
        {
            "cf_llm_bo": [7 + 0.1 * i for i in range(n)],
            "llm_bo_nofb": [8 + 0.11 * i for i in range(n)],  # selisih berbeda: tanpa seri
        }
    )
    comp = Comparison("RQ2", "best_log10_edp", "cf_llm_bo", "llm_bo_nofb")
    out = compare(df, [comp])
    row = out.iloc[0]
    assert row["n_pairs"] == 10 and row["n_dropped"] == 0
    assert row["p_raw"] == pytest.approx(2 / 2**10)
    assert row["median_diff"] == pytest.approx(-(1 + 0.01 * 4.5))
    assert row["p_holm"] == row["p_raw"]  # satu uji dalam keluarga


def test_compare_holm_within_family_only() -> None:
    n = 10
    base = [7 + 0.1 * i for i in range(n)]
    df = _run_frame(
        {
            "cf_llm_bo": base,
            "llm_bo_nofb": [x + 1 + 0.01 * i for i, x in enumerate(base)],
            "random": [x + 1 + 0.02 * i for i, x in enumerate(base)],
        }
    )
    comps = [
        Comparison("fam1", "best_log10_edp", "cf_llm_bo", "llm_bo_nofb"),
        Comparison("fam1", "best_log10_edp", "cf_llm_bo", "random"),
        Comparison("fam2", "best_log10_edp", "cf_llm_bo", "random"),
    ]
    out = compare(df, comps)
    p = 2 / 2**10
    fam1 = out[out["family"] == "fam1"]
    fam2 = out[out["family"] == "fam2"]
    assert fam1["p_holm"].tolist() == pytest.approx([2 * p, 2 * p])
    assert fam2["p_holm"].tolist() == pytest.approx([p])


def test_compare_flags_significance_and_primary() -> None:
    n = 10
    base = [7 + 0.1 * i for i in range(n)]
    df = _run_frame(
        {"cf_llm_bo": base, "llm_bo_nofb": [x + 1 + 0.01 * i for i, x in enumerate(base)]}
    )
    out = compare(
        df, [Comparison("RQ1", "best_log10_edp", "cf_llm_bo", "llm_bo_nofb", primary=True)]
    )
    assert bool(out.iloc[0]["primary"]) and bool(out.iloc[0]["significant"])


def test_compare_unknown_method_or_metric_is_error() -> None:
    df = _run_frame({"cf_llm_bo": [1.0, 2.0], "llm_bo_nofb": [1.5, 2.5]})
    with pytest.raises(StatsError, match="metode"):
        compare(df, [Comparison("f", "best_log10_edp", "cf_llm_bo", "nope")])
    with pytest.raises(StatsError, match="metrik"):
        compare(df, [Comparison("f", "not_a_metric", "cf_llm_bo", "llm_bo_nofb")])


def test_compare_empty_comparison_list_gives_empty_table() -> None:
    out = compare(_run_frame({"cf_llm_bo": [1.0]}), [])
    assert out.empty and "p_holm" in out.columns


# ------------------------------------------------------------------ default plan
def test_default_comparisons_primary_is_cf_vs_nofb_rq1() -> None:
    comps = default_comparisons()
    primary = [c for c in comps if c.primary]
    assert primary, "uji utama RQ1 harus ditandai"
    assert all(c.a == "cf_llm_bo" and c.b == "llm_bo_nofb" for c in primary)
    assert {c.metric for c in primary} >= {"repair_rate"}
    assert all(c.family == "RQ1" for c in primary)


def test_default_comparisons_rq2_covers_all_other_methods() -> None:
    rq2 = [c for c in default_comparisons() if c.family == "RQ2"]
    assert {c.b for c in rq2} == {"random", "vanilla_gp_bo", "llm_only", "llm_bo_nofb"}
    assert all(c.a == "cf_llm_bo" and c.metric == "best_log10_edp" for c in rq2)


def test_default_comparisons_have_no_duplicates() -> None:
    comps = default_comparisons()
    keys = [(c.family, c.metric, c.a, c.b) for c in comps]
    assert len(keys) == len(set(keys))


def test_rq1_primary_uses_llm_stage_vmr_and_full_vmr_is_secondary() -> None:
    comps = default_comparisons()
    assert {c.metric for c in comps if c.primary} == {"repair_rate", "vmr_llm"}
    (full,) = [c for c in comps if c.metric == "vmr"]
    assert not full.primary and (full.a, full.b) == ("cf_llm_bo", "llm_bo_nofb")
    assert full.family != "RQ1"  # uji sekunder tidak ikut memperberat koreksi Holm uji utama
