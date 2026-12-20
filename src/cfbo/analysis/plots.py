"""Gambar hasil (brief §7, M9): konvergensi per workload, batang VMR, batang repair rate.

Fungsi `plot_*` murni: menerima tabel dari `metrics` dan mengembalikan `matplotlib.figure.Figure`
(tanpa pyplot, jadi tanpa state global). `save_pdf` menulis PDF vektor (font TrueType tertanam,
tanpa tanggal pembuatan agar keluaran byte-identik antar-eksekusi). Milik Orang 1.

Konvensi: jurnal menolak duplikasi gambar–tabel, jadi angka yang digambar di sini sebaiknya tidak
diulang di tabel naskah (semuanya tetap ada di summary.csv untuk rujukan).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from cfbo.analysis.metrics import METHOD_ORDER, Reference

# Palet Okabe–Ito (aman bagi buta warna), tetap per metode di semua gambar.
METHOD_COLORS = {
    "random": "#7F7F7F",
    "vanilla_gp_bo": "#0072B2",
    "llm_only": "#E69F00",
    "llm_bo_nofb": "#009E73",
    "cf_llm_bo": "#D55E00",
}
_FALLBACK_COLOR = "#000000"


def _color(method: str) -> str:
    return METHOD_COLORS.get(method, _FALLBACK_COLOR)


def _present(methods: pd.Series) -> list[str]:
    have = set(methods)
    ordered = [m for m in METHOD_ORDER if m in have]
    return ordered + sorted(have - set(ordered))


# ------------------------------------------------------------------------ konvergensi
def plot_convergence(
    curves: pd.DataFrame, workload: str, reference: Reference | None = None
) -> Figure:
    """Best-so-far log10(EDP): median dan pita IQR lintas seed, satu garis per metode.

    Panel bawah menghitung run yang belum punya titik valid pada tiap iterasi (run itu tak ikut
    median di atas). Iterasi tanpa satu pun titik valid dibiarkan kosong, bukan nol.
    """
    sub = curves[curves["workload"] == workload]
    if sub.empty:
        raise ValueError(f"workload {workload!r} tidak ada di data kurva")
    fig = Figure(figsize=(6.4, 4.6), layout="constrained")
    ax, ax_n = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [4, 1]})
    for method in _present(sub["method"]):
        g = sub[sub["method"] == method].sort_values("iter")
        x = g["iter"].to_numpy()
        med = g["median"].to_numpy(dtype=float)
        complete = g["n_no_valid"].to_numpy() == 0
        # Putus-putus: sebagian run belum punya titik valid, jadi median hanya atas run yang sudah
        # punya (run baru yang masuk bisa menaikkan median). Garis penuh: semua run ikut dihitung.
        ax.plot(x, med, color=_color(method), label=method, lw=1.6, ls=":", zorder=2)
        ax.plot(
            x, np.where(complete, med, np.nan), color=_color(method), lw=1.8,
            label=f"_{method}_penuh", zorder=3,
        )  # fmt: skip
        ax.fill_between(
            x,
            g["q25"].to_numpy(dtype=float),
            g["q75"].to_numpy(dtype=float),
            color=_color(method),
            alpha=0.15,
            lw=0,
        )
        ax_n.step(
            x, g["n_no_valid"].to_numpy(dtype=float), where="mid", color=_color(method),
            lw=1.2, label=f"_{method}",
        )  # fmt: skip
    if reference is not None:
        ax.axhline(
            reference.log10_edp, color="black", ls="--", lw=1.0,
            label=f"optimum referensi ({reference.label})",
        )  # fmt: skip
    ax.set_ylabel("log10 EDP valid terbaik (µJ·cycle)")
    ax.set_title(workload)
    handles = [Line2D([], [], color=_color(m), lw=1.8, label=m) for m in _present(sub["method"])]
    handles.append(
        Line2D([], [], color="gray", lw=1.4, ls=":", label="putus-putus: ada run belum valid")
    )
    if reference is not None:
        handles.append(
            Line2D([], [], color="black", lw=1.0, ls="--",
                   label=f"optimum referensi ({reference.label})")
        )  # fmt: skip
    ax.legend(handles=handles, frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    ax_n.set_ylabel("run tanpa\ntitik valid", fontsize=8)
    ax_n.set_xlabel("evaluasi ke-")
    ax_n.set_ylim(bottom=0)
    ax_n.yaxis.get_major_locator().set_params(integer=True)
    ax_n.grid(alpha=0.25)
    return fig


# ----------------------------------------------------------------------------- batang
def _bar_panels(
    runs: pd.DataFrame, value: str, ylabel: str, *, title: str, only_defined: bool
) -> Figure:
    workloads = sorted(runs["workload"].unique())
    fig = Figure(figsize=(3.6 * len(workloads) + 0.6, 3.6), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(workloads), sharey=True, squeeze=False)[0])
    drew_any = False
    for ax, w in zip(axes, workloads, strict=True):
        sub = runs[runs["workload"] == w]
        methods = [
            m for m in _present(sub["method"])
            if not only_defined or sub.loc[sub["method"] == m, value].notna().any()
        ]  # fmt: skip
        meds, los, his = [], [], []
        for m in methods:
            s = sub.loc[sub["method"] == m, value].dropna()
            med = float(s.median()) if len(s) else 0.0
            meds.append(med)
            los.append(med - (float(s.quantile(0.25)) if len(s) else 0.0))
            his.append((float(s.quantile(0.75)) if len(s) else 0.0) - med)
        x = np.arange(len(methods))
        if methods:
            drew_any = True
            ax.bar(x, meds, color=[_color(m) for m in methods], width=0.62)
            ax.errorbar(x, meds, yerr=[los, his], fmt="none", ecolor="black", capsize=3, lw=1)
            for i, m in enumerate(methods):  # titik per seed (semua run, bukan hanya ringkasan)
                s = sub.loc[sub["method"] == m, value].dropna().to_numpy(dtype=float)
                ax.scatter(np.full(len(s), i), s, s=10, color="black", alpha=0.5, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(methods, rotation=25, ha="right", fontsize=8)
        ax.set_title(w, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel(ylabel)
    if not drew_any:
        axes[0].text(0.5, 0.5, "tidak ada data terdefinisi", ha="center", va="center",
                     transform=axes[0].transAxes)  # fmt: skip
    fig.suptitle(title, fontsize=10)
    return fig


def plot_vmr(runs: pd.DataFrame) -> Figure:
    """VMR per metode: median lintas seed, batang galat = IQR, titik = tiap run."""
    return _bar_panels(
        runs, "vmr", "VMR (median per run)", title="Valid mapping ratio", only_defined=False
    )


def plot_repair_rate(runs: pd.DataFrame) -> Figure:
    """Repair rate (valid/upaya) per metode: median atas run yang punya upaya repair."""
    return _bar_panels(
        runs, "repair_rate", "laju repair (median per run)", title="Repair rate",
        only_defined=True,
    )  # fmt: skip


# -------------------------------------------------------------------------------- PDF
def save_pdf(fig: Figure, path: Path | str) -> Path:
    """Simpan sebagai PDF vektor; keluaran deterministik (tanpa tanggal pembuatan)."""
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"save_pdf hanya menulis berkas .pdf, bukan {path.name!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context({"pdf.fonttype": 42}):
        fig.savefig(path, format="pdf", metadata={"CreationDate": None, "Creator": "cfbo"})
    return path
