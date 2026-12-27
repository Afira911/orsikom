"""Tes analysis/plots.py (M9): fungsi murni mengembalikan Figure; PDF harus vektor."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from cfbo.analysis.aggregate import aggregate
from cfbo.analysis.metrics import Reference, convergence_curves, run_metrics
from cfbo.analysis.plots import plot_convergence, plot_repair_rate, plot_vmr, plot_vmr_llm, save_pdf
from cfbo.space import DesignSpace
from tests.synth_runs import write_hand_grid

W = "resnet50_conv3x"
REF = {W: Reference(workload=W, backend="analytical_v2", edp=1e7, label="exact")}


@pytest.fixture
def evals(tmp_path: Path, resnet, arch) -> pd.DataFrame:
    write_hand_grid(tmp_path, DesignSpace(resnet, arch))
    return aggregate(tmp_path, "exp1", strict=True).evals


def _line(fig: Figure, label_prefix: str):
    for ax in fig.axes:
        for ln in ax.get_lines():
            if str(ln.get_label()).startswith(label_prefix):
                return ln
    raise AssertionError(f"garis {label_prefix!r} tidak ada")


# ---------------------------------------------------------------------- konvergensi
def test_convergence_returns_figure_with_one_line_per_method(evals: pd.DataFrame) -> None:
    fig = plot_convergence(convergence_curves(evals), W, REF[W])
    assert isinstance(fig, Figure)
    labels = [ln.get_label() for ax in fig.axes for ln in ax.get_lines()]
    assert any(str(x).startswith("cf_llm_bo") for x in labels)
    assert any(str(x).startswith("random") for x in labels)


def _curves(**n_no_valid: list[int]) -> pd.DataFrame:
    """Kurva buatan: satu baris per (metode, iterasi), median = 9, 8.5, 8."""
    return pd.DataFrame(
        [
            {
                "workload": W,
                "method": m,
                "iter": i,
                "n_runs": 3,
                "n_no_valid": k,
                "median": med,
                "q25": med - 0.1,
                "q75": med + 0.1,
            }  # fmt: skip
            for m, counts in n_no_valid.items()
            for i, k, med in zip((1, 2, 3), counts, (9.0, 8.5, 8.0), strict=True)
        ]
    )


def _ydata(fig: Figure, label: str) -> np.ndarray:
    return np.asarray(_line(fig, label).get_ydata(), dtype=float)


def test_convergence_starts_when_all_runs_of_all_methods_are_valid() -> None:
    fig = plot_convergence(_curves(cf_llm_bo=[1, 0, 0], random=[2, 1, 0]), W, None)
    for method in ("cf_llm_bo", "random"):  # cf sudah lengkap di iter 2, tetap menunggu random
        np.testing.assert_allclose(_ydata(fig, method), [np.nan, np.nan, 8.0])


def _notes(fig: Figure) -> str:
    return " ".join(t.get_text() for t in fig.axes[0].texts)


def test_convergence_omits_only_methods_with_never_valid_runs() -> None:
    curves = _curves(cf_llm_bo=[1, 0, 0], llm_only=[0, 0, 0], random=[2, 1, 1])
    fig = plot_convergence(curves, W, None)
    assert np.isnan(_ydata(fig, "random")).all()
    # random dikeluarkan, jadi awal bersama ditentukan metode lain saja (iter 2)
    for method in ("cf_llm_bo", "llm_only"):
        np.testing.assert_allclose(_ydata(fig, method), [np.nan, 8.5, 8.0])
    assert "random" in _notes(fig)
    assert "cf_llm_bo" not in _notes(fig) and "llm_only" not in _notes(fig)


def test_convergence_names_every_method_when_none_can_be_drawn() -> None:
    fig = plot_convergence(_curves(cf_llm_bo=[1, 1, 1], random=[2, 1, 1]), W, None)
    assert np.isnan(_ydata(fig, "cf_llm_bo")).all()
    assert np.isnan(_ydata(fig, "random")).all()
    assert "cf_llm_bo" in _notes(fig) and "random" in _notes(fig)


def test_convergence_has_no_note_when_all_methods_are_drawn() -> None:
    fig = plot_convergence(_curves(cf_llm_bo=[1, 0, 0], random=[2, 1, 0]), W, None)
    assert _notes(fig) == ""


def test_convergence_draws_reference_line_when_given(evals: pd.DataFrame) -> None:
    with_ref = plot_convergence(convergence_curves(evals), W, REF[W])
    without = plot_convergence(convergence_curves(evals), W, None)
    n_with = sum(len(ax.get_lines()) for ax in with_ref.axes)
    n_without = sum(len(ax.get_lines()) for ax in without.axes)
    assert n_with == n_without + 1
    ref_line = _line(with_ref, "optimum")
    assert np.allclose(np.asarray(ref_line.get_ydata(), dtype=float), math.log10(1e7))


def test_convergence_reports_runs_without_valid_point(evals: pd.DataFrame) -> None:
    fig = plot_convergence(convergence_curves(evals), W, None)
    # panel bawah: jumlah run tanpa titik valid per iterasi (cf: 2,2,1,1,1,1)
    bottom = fig.axes[-1]
    ys = [np.asarray(ln.get_ydata(), dtype=float) for ln in bottom.get_lines()]
    assert any(np.array_equal(y, [2, 2, 1, 1, 1, 1]) for y in ys)


def test_convergence_rejects_unknown_workload(evals: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="workload"):
        plot_convergence(convergence_curves(evals), "tidak_ada", None)


# ----------------------------------------------------------------------- batang
def test_vmr_bars_one_panel_per_workload(evals: pd.DataFrame) -> None:
    fig = plot_vmr(run_metrics(evals, None))
    assert isinstance(fig, Figure)
    assert len(fig.axes) == 1  # satu workload di grid ini
    heights = sorted(p.get_height() for p in fig.axes[0].patches)
    assert heights == pytest.approx([0.0, 0.5])  # random=0, cf median=0,5


def test_repair_rate_bars_only_methods_with_attempts(evals: pd.DataFrame) -> None:
    fig = plot_repair_rate(run_metrics(evals, None))
    ax = fig.axes[0]
    labels = [t.get_text() for t in ax.get_xticklabels()]
    assert labels == ["cf_llm_bo"]  # random tak punya upaya repair
    # median laju repair per run: A=0,5 dan B=0,0 (C tak terdefinisi) → 0,25
    assert ax.patches[0].get_height() == pytest.approx(0.25)


def test_vmr_llm_figure_states_llm_only_evaluation_count() -> None:
    runs = pd.DataFrame(
        {
            "workload": [W, W],
            "method": ["llm_only", "cf_llm_bo"],
            "vmr_llm": [0.5, 0.4],
            "n_evals": [60, 60],
        }
    )
    texts = [t.get_text() for t in plot_vmr_llm(runs).texts]
    assert any("llm_only = 60 evaluasi" in t for t in texts)


# ------------------------------------------------------------------------- PDF
def test_save_pdf_is_vector(tmp_path: Path, evals: pd.DataFrame) -> None:
    fig = plot_convergence(convergence_curves(evals), W, REF[W])
    out = tmp_path / "figures" / "c.pdf"
    save_pdf(fig, out)
    data = out.read_bytes()
    assert data.startswith(b"%PDF")
    assert b"/Subtype /Image" not in data  # tidak ada raster


def test_save_pdf_refuses_non_pdf_suffix(tmp_path: Path, evals: pd.DataFrame) -> None:
    fig = plot_vmr(run_metrics(evals, None))
    with pytest.raises(ValueError, match="pdf"):
        save_pdf(fig, tmp_path / "x.png")
