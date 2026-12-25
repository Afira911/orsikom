"""Tes analysis/aggregate.py (M9): temukan run, gabungkan, mode --strict menolak pelanggaran §7."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from cfbo.analysis.aggregate import (
    AggregateError,
    aggregate,
    discover_runs,
    expected_run_ids,
    typed_evals,
    write_all_evals,
)
from cfbo.space import DesignSpace
from cfbo.store import EVAL_COLUMNS
from tests.synth_runs import (
    bad,
    cf_run_a,
    cf_run_c,
    v,
    write_hand_grid,
    write_run,
)

W = "resnet50_conv3x"


@pytest.fixture
def space(resnet, arch) -> DesignSpace:
    return DesignSpace(resnet, arch)


@pytest.fixture
def grid(tmp_path: Path, space: DesignSpace) -> Path:
    write_hand_grid(tmp_path, space)
    return tmp_path


# ------------------------------------------------------------------------------ discover
def test_discover_runs_sorted_and_scoped_to_exp(tmp_path: Path, space: DesignSpace) -> None:
    for exp in ("exp1", "exp2"):
        for seed in (2, 1):
            write_run(
                tmp_path, space, exp_id=exp, workload=W, method="random", seed=seed,
                outs=[v(1e9)],
            )  # fmt: skip
    (tmp_path / "exp1" / "all_evals.csv").write_text("x")  # berkas gabungan bukan run
    (tmp_path / "exp1" / "figures").mkdir()
    found = discover_runs(tmp_path, "exp1")
    assert [p.relative_to(tmp_path).as_posix() for p in found] == [
        f"exp1/{W}/random/seed_1",
        f"exp1/{W}/random/seed_2",
    ]


def test_discover_runs_missing_experiment_raises(tmp_path: Path) -> None:
    with pytest.raises(AggregateError, match="tidak ada"):
        discover_runs(tmp_path, "nope")


# ------------------------------------------------------------------------------ happy path
def test_aggregate_strict_happy_path(grid: Path) -> None:
    res = aggregate(grid, "exp1", strict=True)
    assert res.issues == []
    assert len(res.runs) == 4
    assert len(res.evals) == 4 * 6
    assert list(res.raw.columns) == list(EVAL_COLUMNS)
    assert set(res.runs["status"]) == {"completed"}


def test_typed_evals_dtypes_and_missing_values(grid: Path) -> None:
    ev = aggregate(grid, "exp1", strict=True).evals
    assert ev["valid"].dtype == bool
    assert ev["is_repair"].dtype == bool
    assert pd.api.types.is_float_dtype(ev["edp"])
    assert ev["edp"].isna().sum() == (~ev["valid"]).sum()
    assert ev["parent_iter"].isna().sum() > 0
    row = ev[(ev["seed"] == 1) & (ev["method"] == "cf_llm_bo") & (ev["iter"] == 3)].iloc[0]
    assert row["is_repair"] and row["parent_iter"] == 2 and row["valid"]
    assert row["edp"] == 1e9
    assert row["prompt_tokens"] == 10


def test_write_all_evals_preserves_rows_exactly(grid: Path, tmp_path: Path) -> None:
    res = aggregate(grid, "exp1", strict=True)
    out = tmp_path / "all_evals.csv"
    write_all_evals(res, out)
    with out.open(newline="", encoding="utf-8") as f:
        records = list(csv.reader(f))
    assert tuple(records[0]) == EVAL_COLUMNS
    assert len(records) == 1 + 24
    # nilai persis sama dengan berkas per-run (float repr round-trip, bool True/False)
    src = grid / "exp1" / W / "cf_llm_bo" / "seed_1" / "evals.csv"
    with src.open(newline="", encoding="utf-8") as f:
        src_rows = list(csv.reader(f))[1:]
    got = [r for r in records[1:] if r[0].endswith("cf_llm_bo/seed_1")]
    assert got == src_rows


def test_aggregate_is_deterministic(grid: Path) -> None:
    a = aggregate(grid, "exp1", strict=True).raw
    b = aggregate(grid, "exp1", strict=True).raw
    pd.testing.assert_frame_equal(a, b)


def test_typed_evals_rejects_missing_columns() -> None:
    with pytest.raises(AggregateError, match="kolom"):
        typed_evals(pd.DataFrame({"run_id": ["x"]}))


# ------------------------------------------------------------------------------ strict
def _evals_path(root: Path, method: str = "cf_llm_bo", seed: int = 1) -> Path:
    return root / "exp1" / W / method / f"seed_{seed}" / "evals.csv"


def _meta_path(root: Path, method: str = "cf_llm_bo", seed: int = 1) -> Path:
    return root / "exp1" / W / method / f"seed_{seed}" / "meta.json"


def _edit_meta(path: Path, **over: object) -> None:
    meta = json.loads(path.read_text())
    meta.update(over)
    path.write_text(json.dumps(meta))


def test_strict_rejects_aborted_run(tmp_path: Path, space: DesignSpace) -> None:
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="random", seed=1,
        outs=[v(1e9), bad()], status="aborted", budget=10,
    )  # fmt: skip
    with pytest.raises(AggregateError, match=r"random/seed_1.*completed"):
        aggregate(tmp_path, "exp1", strict=True)


def test_strict_rejects_tampered_row(grid: Path) -> None:
    p = _evals_path(grid)
    with p.open(newline="", encoding="utf-8") as f:
        records = list(csv.reader(f))
    idx = EVAL_COLUMNS.index("valid")
    assert records[1][idx] == "False"  # iter 1 invalid → paksa valid=True tanpa edp
    records[1][idx] = "True"
    with p.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(records)
    with pytest.raises(AggregateError, match=r"cf_llm_bo/seed_1"):
        aggregate(grid, "exp1", strict=True)


def test_strict_rejects_truncated_row(grid: Path) -> None:
    p = _evals_path(grid)
    p.write_text(p.read_text().rstrip("\n").rsplit(",", 3)[0] + "\n")
    with pytest.raises(AggregateError, match=r"cf_llm_bo/seed_1"):
        aggregate(grid, "exp1", strict=True)


def test_strict_rejects_meta_row_count_mismatch(grid: Path) -> None:
    _edit_meta(_meta_path(grid), n_evals_done=5, status="running", finished_utc=None)
    with pytest.raises(AggregateError, match=r"cf_llm_bo/seed_1"):
        aggregate(grid, "exp1", strict=True)


def test_strict_rejects_rows_not_equal_budget(tmp_path: Path, space: DesignSpace) -> None:
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="random", seed=1,
        outs=[v(1e9), v(2e9)], budget=3, n_evals_done=3,
    )  # fmt: skip
    with pytest.raises(AggregateError, match=r"random/seed_1"):
        aggregate(tmp_path, "exp1", strict=True)


def test_strict_rejects_fallback_count_mismatch(grid: Path) -> None:
    # cf seed 2 punya 1 fallback_random di evals; meta bilang 0
    _edit_meta(_meta_path(grid, seed=2), fallback_count=0)
    with pytest.raises(AggregateError, match=r"fallback"):
        aggregate(grid, "exp1", strict=True)


def test_strict_rejects_meta_that_disagrees_with_path(grid: Path) -> None:
    _edit_meta(_meta_path(grid), seed=99, run_id="exp1/resnet50_conv3x/cf_llm_bo/seed_99")
    with pytest.raises(AggregateError, match=r"cf_llm_bo/seed_1"):
        aggregate(grid, "exp1", strict=True)


def test_strict_rejects_malformed_llm_log(grid: Path) -> None:
    p = grid / "exp1" / W / "cf_llm_bo" / "seed_1" / "llm_log.jsonl"
    p.write_text(p.read_text() + "{not json}\n")
    with pytest.raises(AggregateError, match=r"cf_llm_bo/seed_1"):
        aggregate(grid, "exp1", strict=True)


def test_strict_rejects_missing_expected_run(grid: Path) -> None:
    expected = [f"exp1/{W}/cf_llm_bo/seed_{s}" for s in (1, 2, 3, 4)] + [f"exp1/{W}/random/seed_1"]
    with pytest.raises(AggregateError, match=r"seed_4"):
        aggregate(grid, "exp1", strict=True, expected=expected)


def test_strict_rejects_unexpected_run(grid: Path) -> None:
    expected = [f"exp1/{W}/cf_llm_bo/seed_{s}" for s in (1, 2, 3)]
    with pytest.raises(AggregateError, match=r"random/seed_1"):
        aggregate(grid, "exp1", strict=True, expected=expected)


def test_strict_collects_all_problems_in_one_error(grid: Path) -> None:
    _edit_meta(_meta_path(grid, seed=2), fallback_count=0)
    p = _evals_path(grid, seed=3)
    p.write_text(p.read_text().rstrip("\n").rsplit(",", 3)[0] + "\n")
    with pytest.raises(AggregateError) as ei:
        aggregate(grid, "exp1", strict=True)
    msg = str(ei.value)
    assert "seed_2" in msg and "seed_3" in msg


# ------------------------------------------------------------------------------ non-strict
def test_non_strict_skips_broken_runs_and_reports_issues(grid: Path) -> None:
    p = _evals_path(grid, seed=3)
    p.write_text(p.read_text().rstrip("\n").rsplit(",", 3)[0] + "\n")
    res = aggregate(grid, "exp1", strict=False)
    assert len(res.runs) == 3
    assert any("cf_llm_bo/seed_3" in s for s in res.issues)
    assert "exp1/resnet50_conv3x/cf_llm_bo/seed_3" not in set(res.evals["run_id"])


def test_non_strict_keeps_aborted_run_flagged(tmp_path: Path, space: DesignSpace) -> None:
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="random", seed=1,
        outs=[v(1e9), bad()], status="aborted", budget=10,
    )  # fmt: skip
    res = aggregate(tmp_path, "exp1", strict=False)
    assert res.runs["status"].tolist() == ["aborted"]
    assert len(res.evals) == 2
    assert any("aborted" in w for w in res.warnings)


def test_no_runs_found_is_an_error_in_both_modes(tmp_path: Path) -> None:
    (tmp_path / "exp1").mkdir()
    for strict in (True, False):
        with pytest.raises(AggregateError, match="tidak ada run"):
            aggregate(tmp_path, "exp1", strict=strict)


# ------------------------------------------------------------------------------ peringatan
def test_warns_when_fallback_exceeds_five_percent(tmp_path: Path, space: DesignSpace) -> None:
    outs = [v(1e9, stage="llm", source="fallback_random")] + [v(1e9 + i) for i in range(1, 11)]
    write_run(tmp_path, space, exp_id="exp1", workload=W, method="llm_only", seed=1, outs=outs)
    res = aggregate(tmp_path, "exp1", strict=True)
    assert any("fallback" in w and "5%" in w for w in res.warnings)


def test_no_fallback_warning_at_exactly_five_percent(tmp_path: Path, space: DesignSpace) -> None:
    outs = [v(1e9, stage="llm", source="fallback_random")] + [v(1e9 + i) for i in range(1, 20)]
    write_run(tmp_path, space, exp_id="exp1", workload=W, method="llm_only", seed=1, outs=outs)
    res = aggregate(tmp_path, "exp1", strict=True)
    assert not any("fallback" in w for w in res.warnings)


def test_warns_on_dirty_tree_and_mixed_commits(tmp_path: Path, space: DesignSpace) -> None:
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="random", seed=1,
        outs=[v(1e9)], git_commit="aaa", git_dirty=True,
    )  # fmt: skip
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="random", seed=2,
        outs=[v(1e9)], git_commit="bbb",
    )  # fmt: skip
    res = aggregate(tmp_path, "exp1", strict=True)
    assert any("dirty" in w for w in res.warnings)
    assert any("git_commit" in w for w in res.warnings)


def test_rejects_mixed_backends_within_one_workload(tmp_path: Path, space: DesignSpace) -> None:
    write_run(tmp_path, space, exp_id="exp1", workload=W, method="random", seed=1, outs=[v(1e9)])
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="random", seed=2,
        outs=[v(1e9)], backend="timeloop@x",
    )  # fmt: skip
    with pytest.raises(AggregateError, match="backend"):
        aggregate(tmp_path, "exp1", strict=True)


# ------------------------------------------------------------------------------ expected
def test_expected_run_ids_is_full_grid() -> None:
    exp = SimpleNamespace(
        exp_id="e", workloads=["w1", "w2"], methods=["random", "cf_llm_bo"], seeds=[42, 7]
    )
    ids = expected_run_ids(exp)
    assert len(ids) == 8 and len(set(ids)) == 8
    assert "e/w2/cf_llm_bo/seed_7" in ids


def test_cf_runs_roundtrip_values(tmp_path: Path, space: DesignSpace) -> None:
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="cf_llm_bo", seed=1, outs=cf_run_a()
    )
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="cf_llm_bo", seed=3, outs=cf_run_c()
    )
    ev = aggregate(tmp_path, "exp1", strict=True).evals
    a = ev[ev["seed"] == 1].sort_values("iter")
    assert a["valid"].tolist() == [False, False, True, True, False, True]
    assert a["stage"].tolist() == ["llm"] * 3 + ["bo"] * 3


# ------------------------------------------------------------------ backend timeloop@<tag>
def _tl_run(root: Path, space: DesignSpace, seed: int, tag: str) -> Path:
    """meta.backend = "timeloop", baris evals.csv = "timeloop@<tag>" (seperti runner + M4)."""
    return write_run(
        root, space, exp_id="exp1", workload=W, method="random", seed=seed,
        outs=[v(1e9), bad()], backend=f"timeloop@{tag}", meta_over_backend="timeloop",
    )  # fmt: skip


def test_strict_accepts_timeloop_run_with_tagged_rows(tmp_path: Path, space: DesignSpace) -> None:
    for seed in (1, 2):
        _tl_run(tmp_path, space, seed, "abc")
    res = aggregate(tmp_path, "exp1", strict=True)
    assert res.issues == [] and len(res.runs) == 2
    assert set(res.evals["backend"]) == {"timeloop@abc"}


def test_strict_rejects_mixed_image_tags_across_runs(tmp_path: Path, space: DesignSpace) -> None:
    _tl_run(tmp_path, space, 1, "abc")
    _tl_run(tmp_path, space, 2, "def")
    with pytest.raises(AggregateError, match="campuran"):
        aggregate(tmp_path, "exp1", strict=True)


def test_strict_rejects_mixed_image_tags_within_run(tmp_path: Path, space: DesignSpace) -> None:
    run = _tl_run(tmp_path, space, 1, "abc")
    path = run / "evals.csv"
    head, first, second = path.read_text().splitlines(keepends=True)
    path.write_text(head + first + second.replace("timeloop@abc", "timeloop@def"))
    with pytest.raises(AggregateError, match="campuran"):
        aggregate(tmp_path, "exp1", strict=True)


@pytest.mark.parametrize("row_backend", ["timeloop", "timeloop@", "timeloop@unspecified",
                                         "timeloopx@abc", "analytical_v2"])  # fmt: skip
def test_strict_rejects_bad_timeloop_row_backend(
    tmp_path: Path, space: DesignSpace, row_backend: str
) -> None:
    write_run(
        tmp_path, space, exp_id="exp1", workload=W, method="random", seed=1, outs=[v(1e9)],
        backend=row_backend, meta_over_backend="timeloop",
    )  # fmt: skip
    with pytest.raises(AggregateError, match="backend"):
        aggregate(tmp_path, "exp1", strict=True)
