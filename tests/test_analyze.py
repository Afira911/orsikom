"""Tes orkestrasi analisis (M9): analyze_experiment dan entri `python -m cfbo.analysis`."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import pandas as pd
import pytest

from cfbo.analysis.__main__ import main
from cfbo.analysis.aggregate import AggregateError, analyze_experiment
from cfbo.space import DesignSpace
from cfbo.store import EVAL_COLUMNS
from tests.synth_runs import write_hand_grid

W = "resnet50_conv3x"
REAL_REF = Path(__file__).resolve().parents[1] / "results" / "reference_optimum.json"


@pytest.fixture
def grid(tmp_path: Path, resnet, arch) -> Path:
    write_hand_grid(tmp_path, DesignSpace(resnet, arch))
    return tmp_path


def test_analyze_writes_all_outputs(grid: Path) -> None:
    out = analyze_experiment(grid, "exp1", strict=True, reference_path=REAL_REF)
    exp_dir = grid / "exp1"
    for name in ("all_evals.csv", "summary.csv", "stats.csv", "run_metrics.csv"):
        assert (exp_dir / name).is_file(), name
    pdfs = sorted(p.name for p in (exp_dir / "figures").glob("*.pdf"))
    assert pdfs == ["convergence_resnet50_conv3x.pdf", "repair_rate.pdf", "vmr.pdf", "vmr_llm.pdf"]
    assert out.warnings is not None


def test_analyze_outputs_have_expected_shape(grid: Path) -> None:
    analyze_experiment(grid, "exp1", strict=True, reference_path=REAL_REF)
    exp_dir = grid / "exp1"
    with (exp_dir / "all_evals.csv").open(newline="") as f:
        assert tuple(next(csv.reader(f))) == EVAL_COLUMNS
    summary = pd.read_csv(exp_dir / "summary.csv")
    assert set(summary["method"]) == {"cf_llm_bo", "random"}
    assert len(pd.read_csv(exp_dir / "run_metrics.csv")) == 4
    stats = pd.read_csv(exp_dir / "stats.csv")
    assert {"family", "metric", "a", "b", "n_pairs", "p_raw", "p_holm", "primary"} <= set(stats)


def test_analyze_is_deterministic(grid: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    analyze_experiment(grid, "exp1", strict=True, reference_path=REAL_REF)
    first = {n: (grid / "exp1" / n).read_bytes() for n in ("summary.csv", "stats.csv")}
    analyze_experiment(grid, "exp1", strict=True, reference_path=REAL_REF)
    second = {n: (grid / "exp1" / n).read_bytes() for n in first}
    assert first == second


def test_analyze_ignores_its_own_outputs_when_rerun(grid: Path) -> None:
    analyze_experiment(grid, "exp1", strict=True, reference_path=None)
    res = analyze_experiment(grid, "exp1", strict=True, reference_path=None)
    assert res.n_runs == 4


def test_analyze_without_reference_leaves_gap_empty_and_warns(grid: Path) -> None:
    res = analyze_experiment(grid, "exp1", strict=True, reference_path=None)
    assert any("referensi" in w for w in res.warnings)
    assert pd.read_csv(grid / "exp1" / "run_metrics.csv")["gap_log10"].isna().all()


def test_analyze_strict_failure_writes_nothing(grid: Path) -> None:
    meta = grid / "exp1" / W / "random" / "seed_1" / "meta.json"
    meta.write_text(meta.read_text().replace('"completed"', '"running"'))
    with pytest.raises(AggregateError):
        analyze_experiment(grid, "exp1", strict=True, reference_path=None)
    assert not (grid / "exp1" / "summary.csv").exists()
    assert not (grid / "exp1" / "figures").exists()


# --------------------------------------------------------------------------- entri CLI
def test_main_aggregate_strict_ok(grid: Path, capsys: pytest.CaptureFixture[str]) -> None:
    code = main(["aggregate", "--exp-id", "exp1", "--results-dir", str(grid), "--strict"])
    assert code == 0
    assert (grid / "exp1" / "all_evals.csv").is_file()
    assert "4 run" in capsys.readouterr().out


def test_main_aggregate_strict_failure_exit_1(
    grid: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shutil.rmtree(grid / "exp1" / W / "random")
    # grid yang diharapkan tak lengkap → strict gagal bila --config diberikan
    cfg = grid / "exp.yaml"
    cfg.write_text(
        "exp_id: exp1\nbackend: analytical_v2\nmethods: [random, cf_llm_bo]\n"
        f"workloads: [{W}]\nseeds: [1, 2, 3]\nbudget: 6\nn_llm: 3\nvanilla_n_init: 3\n"
        "llm: {provider: scripted, model: m, temperature: 0.7, thinking_level: MEDIUM}\n"
        "gp: {pool_size: 100, ei_xi: 0.01, penalty_lambda: 1.5}\n"
    )
    code = main(
        ["aggregate", "--exp-id", "exp1", "--results-dir", str(grid), "--strict",
         "--config", str(cfg)]
    )  # fmt: skip
    assert code == 1
    assert "random/seed_1" in capsys.readouterr().err


def test_main_analyze_ok(grid: Path) -> None:
    code = main(
        ["analyze", "--exp-id", "exp1", "--results-dir", str(grid), "--reference", str(REAL_REF)]
    )
    assert code == 0
    assert (grid / "exp1" / "figures" / "vmr.pdf").is_file()


def test_main_usage_error_exit_2(grid: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["aggregate", "--exp-id", "tidak_ada", "--results-dir", str(grid)]) == 2
    assert "tidak ada" in capsys.readouterr().err
    assert (
        main(["analyze", "--exp-id", "exp1", "--results-dir", str(grid), "--reference", "x"]) == 2
    )
