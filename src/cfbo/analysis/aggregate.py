"""Penggabungan hasil per-run dan orkestrasi analisis (brief §7, M9). Milik Orang 1.

Tata letak masukan (dari runner, M5): `<results>/<exp_id>/<workload>/<method>/seed_<seed>/` berisi
`evals.csv`, `llm_log.jsonl`, `meta.json`. Keluaran ditulis di `<results>/<exp_id>/`:
`all_evals.csv`, `run_metrics.csv`, `summary.csv`, `stats.csv`, `figures/*.pdf`.

Mode `strict` menolak *semua* pelanggaran sekaligus (satu `AggregateError` memuat daftarnya):
skema §7 (lewat validator `store`), status bukan `completed`, jumlah baris tak sama dengan
`meta.n_evals_done`/`budget`, meta tak cocok dengan path atau baris, `fallback_count` tak cocok
dengan baris `fallback_random`, `llm_log.jsonl` rusak, backend campuran dalam satu eksperimen,
dan (bila grid yang diharapkan diberikan) run yang hilang atau berlebih. Mode non-strict melewati
run yang bermasalah dan melaporkannya di `issues`. Hal yang bukan pelanggaran §7 tetapi perlu
dilihat (fallback > 5%, pohon git kotor, commit campuran, run belum selesai) masuk `warnings`.

Catatan arsitektur: modul ini dan `plots.save_pdf` adalah tepi I/O sisi analisis; fungsi
`metrics`/`stats` dan pembuat `Figure` tetap murni.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from cfbo.analysis.metrics import (
    METHOD_ORDER,
    Reference,
    convergence_curves,
    load_reference,
    run_metrics,
    summarize,
)
from cfbo.analysis.plots import plot_convergence, plot_repair_rate, plot_vmr, plot_vmr_llm, save_pdf
from cfbo.analysis.stats import compare, default_comparisons
from cfbo.store import EVAL_COLUMNS, RunStore, StoreError, validate_evals_rows

_SEED_DIR = re.compile(r"seed_(\d+)")
FALLBACK_LIMIT_PCT = 5  # brief §6: run dengan fallback > 5% diulang

_BOOL_COLS = ("is_repair", "valid", "surrogate_trained")
_INT_COLS = ("seed", "iter")
_NULLABLE_INT_COLS = ("parent_iter", "prompt_tokens", "completion_tokens", "llm_retries")
_FLOAT_COLS = (
    "energy_uj", "latency_cycles", "area_mm2", "edp", "log10_edp", "violation_severity",
    "predicted_log_edp", "predicted_p_valid", "wall_time_s",
)  # fmt: skip


class AggregateError(ValueError):
    """Data hasil tak lolos pemeriksaan (mode strict) atau tak bisa digabung. Kode keluar 1."""


class AnalysisInputError(AggregateError):
    """Masukan tak ada (folder eksperimen, run, berkas referensi). Kode keluar 2."""


@dataclass
class AggregateResult:
    raw: pd.DataFrame  # semua baris evals.csv apa adanya (string), urutan kolom §7
    evals: pd.DataFrame  # sama, bertipe (lihat `typed_evals`)
    runs: pd.DataFrame  # satu baris per run: metadata dari meta.json
    issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class AnalysisResult:
    n_runs: int
    n_evals: int
    warnings: list[str]
    outputs: list[Path]


# -------------------------------------------------------------------------- temukan
def expected_run_ids(exp: Any) -> list[str]:
    """Grid lengkap `<exp>/<workload>/<method>/seed_<seed>` dari konfigurasi eksperimen."""
    return [
        f"{exp.exp_id}/{w}/{m}/seed_{s}"
        for w in exp.workloads
        for m in exp.methods
        for s in exp.seeds
    ]


def discover_runs(results_dir: Path | str, exp_id: str) -> list[Path]:
    """Folder run milik `exp_id`, urut (workload, metode, seed numerik)."""
    exp_dir = Path(results_dir) / exp_id
    if not exp_dir.is_dir():
        raise AnalysisInputError(f"tidak ada folder eksperimen: {exp_dir}")
    found = [p for p in exp_dir.glob("*/*/seed_*") if p.is_dir() and _SEED_DIR.fullmatch(p.name)]

    def key(p: Path) -> tuple[str, int, int, str]:
        workload, method = p.parent.parent.name, p.parent.name
        rank = METHOD_ORDER.index(method) if method in METHOD_ORDER else len(METHOD_ORDER)
        return (workload, rank, int(p.name.removeprefix("seed_")), method)

    return sorted(found, key=key)


# ---------------------------------------------------------------------------- tipe
def typed_evals(raw: pd.DataFrame) -> pd.DataFrame:
    """Ubah kolom string evals.csv menjadi bertipe. Nilai kosong → NaN/NA."""
    if set(raw.columns) != set(EVAL_COLUMNS):
        missing = sorted(set(EVAL_COLUMNS) - set(raw.columns))
        extra = sorted(set(raw.columns) - set(EVAL_COLUMNS))
        raise AggregateError(f"kolom tidak sesuai skema §7: hilang={missing}, lebih={extra}")
    df = raw[list(EVAL_COLUMNS)].copy()
    for c in _BOOL_COLS:
        bad = ~df[c].isin(["True", "False"])
        if bad.any():
            raise AggregateError(f"kolom {c}: nilai bukan True/False: {df.loc[bad, c].iloc[0]!r}")
        df[c] = (df[c] == "True").astype(bool)
    for c in _INT_COLS:
        df[c] = pd.to_numeric(df[c]).astype("int64")
    for c in _NULLABLE_INT_COLS:
        df[c] = pd.to_numeric(df[c].replace("", pd.NA)).astype("Int64")
    for c in _FLOAT_COLS:
        df[c] = pd.to_numeric(df[c].replace("", math.nan)).astype("float64")
    return df.reset_index(drop=True)


# ------------------------------------------------------------------------- satu run
def _backend_matches(meta_backend: str, row_backend: str) -> bool:
    """meta.backend vs kolom backend. Untuk Timeloop baris memuat tag image: `timeloop@<tag>`."""
    if meta_backend != "timeloop":
        return meta_backend == row_backend
    name, sep, tag = row_backend.partition("@")
    return name == "timeloop" and sep == "@" and tag not in ("", "unspecified")


def _rel_id(run_dir: Path) -> str:
    seed = run_dir.name
    method_dir = run_dir.parent
    workload_dir = method_dir.parent
    return f"{workload_dir.parent.name}/{workload_dir.name}/{method_dir.name}/{seed}"


def _load_run(
    run_dir: Path, *, strict: bool
) -> tuple[dict[str, Any], list[dict[str, str]], list[str]]:
    """Baca satu run. Kembalikan (meta, baris, masalah). Berhenti di masalah pertama berkas."""
    run_id = _rel_id(run_dir)
    store = RunStore(run_dir)
    problems: list[str] = []
    try:
        meta = store.read_meta()
        rows = store.read_evals(validate=False)
        validate_evals_rows(rows)
    except StoreError as exc:
        return {}, [], [f"{run_id}: {exc}"]

    exp_id, workload, method, seed_dir = run_id.split("/")
    seed = int(seed_dir.removeprefix("seed_"))
    if meta["run_id"] != run_id:
        problems.append(f"{run_id}: meta.run_id {meta['run_id']!r} tidak cocok dengan path")
    for k, want in (("exp_id", exp_id), ("workload", workload), ("method", method), ("seed", seed)):
        if meta[k] != want:
            problems.append(f"{run_id}: meta.{k} {meta[k]!r} tidak cocok dengan path ({want!r})")
    if rows and rows[0]["run_id"] != run_id:
        problems.append(f"{run_id}: kolom run_id di evals.csv ({rows[0]['run_id']!r}) tak cocok")
    if len(rows) != meta["n_evals_done"]:
        problems.append(f"{run_id}: {len(rows)} baris, meta.n_evals_done {meta['n_evals_done']}")
    n_fallback = sum(1 for r in rows if r["candidate_source"] == "fallback_random")
    if meta["fallback_count"] != n_fallback:
        problems.append(
            f"{run_id}: meta.fallback_count {meta['fallback_count']} != {n_fallback} baris "
            "fallback_random"
        )
    for b in sorted({r["backend"] for r in rows}):
        if not _backend_matches(meta["backend"], b):
            problems.append(
                f"{run_id}: meta.backend {meta['backend']!r} tidak cocok dengan backend {b!r} "
                "di evals.csv"
            )
    if strict and meta["status"] != "completed":
        problems.append(f"{run_id}: status {meta['status']!r}, strict menuntut completed")
    try:
        for entry in store.read_llm_log():
            if entry["run_id"] != run_id:
                problems.append(f"{run_id}: llm_log memuat run_id {entry['run_id']!r}")
                break
    except StoreError as exc:
        problems.append(f"{run_id}: {exc}")
    return meta, rows, problems


# --------------------------------------------------------------------------- gabung
def aggregate(
    results_dir: Path | str,
    exp_id: str,
    *,
    strict: bool = False,
    expected: Iterable[str] | None = None,
) -> AggregateResult:
    dirs = discover_runs(results_dir, exp_id)
    if not dirs:
        raise AnalysisInputError(f"tidak ada run di {Path(results_dir) / exp_id}")

    issues: list[str] = []
    warnings: list[str] = []
    metas: list[dict[str, Any]] = []
    all_rows: list[dict[str, str]] = []
    for d in dirs:
        meta, rows, problems = _load_run(d, strict=strict)
        if problems:
            issues.extend(problems)
            continue
        metas.append(meta)
        all_rows.extend(rows)

    found_ids = {_rel_id(d) for d in dirs}
    if expected is not None:
        want = set(expected)
        issues.extend(f"{rid}: run diharapkan tetapi tidak ada" for rid in sorted(want - found_ids))
        issues.extend(f"{rid}: run ada tetapi tidak diharapkan" for rid in sorted(found_ids - want))

    # Dari baris, bukan meta: tag image Timeloop hanya ada di kolom backend evals.csv.
    backends = sorted({r["backend"] for r in all_rows})
    if len(backends) > 1:
        issues.append(f"backend campuran dalam satu eksperimen: {backends}")

    if strict and issues:
        raise AggregateError(
            f"{len(issues)} masalah pada eksperimen {exp_id}:\n"
            + "\n".join(f"  - {s}" for s in issues)
        )

    for m in metas:
        if m["status"] != "completed":
            warnings.append(
                f"{m['run_id']}: status {m['status']} ({m['n_evals_done']}/{m['budget']})"
            )
        n = m["n_evals_done"]
        if n and m["fallback_count"] * 100 > FALLBACK_LIMIT_PCT * n:
            warnings.append(
                f"{m['run_id']}: fallback {m['fallback_count']}/{n} evaluasi "
                f"({100 * m['fallback_count'] / n:.1f}%) melebihi {FALLBACK_LIMIT_PCT}%; "
                "brief §6 meminta run diulang"
            )
    dirty = [m["run_id"] for m in metas if m["git_dirty"]]
    if dirty:
        shown = ", ".join(dirty[:3]) + (" …" if len(dirty) > 3 else "")
        warnings.append(f"git_dirty=True pada {len(dirty)} run (pohon kerja kotor): {shown}")
    commits = sorted({str(m["git_commit"]) for m in metas})
    if len(commits) > 1:
        warnings.append(f"git_commit berbeda dalam satu eksperimen: {commits}")

    raw = pd.DataFrame(all_rows, columns=list(EVAL_COLUMNS), dtype=str)
    runs = pd.DataFrame(
        [
            {
                "run_id": m["run_id"], "exp_id": m["exp_id"], "workload": m["workload"],
                "method": m["method"], "seed": m["seed"], "status": m["status"],
                "backend": m["backend"], "budget": m["budget"], "n_evals": m["n_evals_done"],
                "fallback_count": m["fallback_count"],
                "convergence_warnings": m["convergence_warnings"],
                "git_commit": m["git_commit"], "git_dirty": m["git_dirty"], "n_llm": m["n_llm"],
                "llm_model": m["llm_model"],
            }
            for m in metas
        ]
    )  # fmt: skip
    return AggregateResult(
        raw=raw, evals=typed_evals(raw), runs=runs, issues=issues, warnings=warnings
    )


def write_all_evals(result: AggregateResult, path: Path | str) -> Path:
    """Tulis `all_evals.csv`: baris persis seperti di evals.csv tiap run, urutan kolom §7."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(EVAL_COLUMNS)
        w.writerows(result.raw[list(EVAL_COLUMNS)].itertuples(index=False, name=None))
    return path


# ------------------------------------------------------------------------- analisis
def _write_csv(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return path


def analyze_experiment(
    results_dir: Path | str,
    exp_id: str,
    *,
    strict: bool = True,
    expected: Sequence[str] | None = None,
    reference_path: Path | str | None = None,
) -> AnalysisResult:
    """Gabungkan, hitung metrik/uji, gambar, lalu tulis semua keluaran. Tidak menulis apa pun
    bila penggabungan (strict) atau perhitungan gagal."""
    res = aggregate(results_dir, exp_id, strict=strict, expected=expected)
    warnings = list(res.warnings)
    if res.evals.empty:
        raise AggregateError(f"eksperimen {exp_id}: tidak ada baris evaluasi")

    reference: dict[str, Reference] | None = None
    if reference_path is None:
        warnings.append("tanpa berkas optimum referensi: kolom gap dikosongkan")
    else:
        ref_path = Path(reference_path)
        if not ref_path.is_file():
            raise AnalysisInputError(f"berkas referensi tidak ada: {ref_path}")
        reference = load_reference(ref_path)
        for w, backend in sorted(res.runs.groupby("workload")["backend"].first().items()):
            ref = reference.get(str(w))
            if ref is None:
                warnings.append(f"{w}: tak ada optimum referensi; gap dikosongkan")
            elif ref.backend != backend:
                warnings.append(
                    f"{w}: optimum referensi untuk backend {ref.backend!r} tidak berlaku untuk "
                    f"{backend!r}; gap dikosongkan"
                )

    runs = run_metrics(res.evals, reference)
    curves = convergence_curves(res.evals)
    summary = summarize(runs)
    stats = (
        compare(runs, default_comparisons())
        if _has_all_methods(runs)
        else _partial_stats(runs, warnings)
    )

    figs = {
        f"convergence_{w}.pdf": plot_convergence(curves, w, (reference or {}).get(w))
        for w in sorted(runs["workload"].unique())
    }
    figs["vmr.pdf"] = plot_vmr(runs)
    figs["vmr_llm.pdf"] = plot_vmr_llm(runs)
    figs["repair_rate.pdf"] = plot_repair_rate(runs)

    exp_dir = Path(results_dir) / exp_id
    outputs = [
        write_all_evals(res, exp_dir / "all_evals.csv"),
        _write_csv(runs, exp_dir / "run_metrics.csv"),
        _write_csv(summary, exp_dir / "summary.csv"),
        _write_csv(stats, exp_dir / "stats.csv"),
    ]
    outputs += [save_pdf(fig, exp_dir / "figures" / name) for name, fig in sorted(figs.items())]
    return AnalysisResult(
        n_runs=len(res.runs), n_evals=len(res.evals), warnings=warnings, outputs=outputs
    )


def _has_all_methods(runs: pd.DataFrame) -> bool:
    return set(METHOD_ORDER) <= set(runs["method"])


def _partial_stats(runs: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    """Hanya jalankan perbandingan yang kedua metodenya ada (sanity/eksperimen sebagian)."""
    present = set(runs["method"])
    plan = [c for c in default_comparisons() if c.a in present and c.b in present]
    skipped = len(default_comparisons()) - len(plan)
    if skipped:
        warnings.append(f"{skipped} uji dilewati karena metode tidak lengkap di eksperimen ini")
    return compare(runs, plan)


__all__ = [
    "AggregateError",
    "AggregateResult",
    "AnalysisInputError",
    "AnalysisResult",
    "aggregate",
    "analyze_experiment",
    "discover_runs",
    "expected_run_ids",
    "typed_evals",
    "write_all_evals",
]
