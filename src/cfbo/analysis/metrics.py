"""Metrik analisis (brief §7, M9). Milik Orang 1.

Semua fungsi murni: menerima `DataFrame` bertipe dari `aggregate.typed_evals` (satu baris per
evaluasi) dan mengembalikan `DataFrame` baru. Tanpa I/O kecuali `load_reference`.

Definisi (satu tempat, agar naskah dan kode sama):

- **VMR** (valid mapping ratio) satu run = evaluasi valid / seluruh evaluasi run itu (metrik
  sekunder).
- **VMR tahap LLM** (`vmr_llm`, uji utama RQ1) = porsi valid dari semua baris `stage=llm`,
  termasuk `fallback_random`. NaN bila run tak punya tahap LLM. Pada `llm_only` seluruh
  evaluasi bertahap LLM, jadi jendelanya tidak sama dengan cf/nofb (20 evaluasi).
- **best valid EDP** = EDP valid terkecil dalam run; kosong (NaN) bila run tak punya titik valid.
  Run tanpa titik valid tidak diberi nilai pengganti; ia dihitung di `n_runs` tetapi tidak di
  `n_runs_with_valid`.
- **repair rate** = (evaluasi `is_repair` yang valid) / (evaluasi `is_repair`). Tidak
  terdefinisi (NaN) bila run tak punya upaya repair. Ringkasan memberi dua bentuk: median per run
  dan "pooled" (jumlah valid / jumlah upaya atas semua run).
- **iterasi sampai valid pertama** = `iter` terkecil dengan `valid=True`.
- **best-so-far** = log10(EDP valid terkecil sampai iterasi itu); kosong sampai titik valid pertama.
- **gap ke optimum referensi** = log10(best) − log10(optimum) (dekade) dan best/optimum − 1.
  Hanya bila backend run sama dengan backend referensi; bila tidak, kosong.
- Kuantil memakai interpolasi linear (default numpy/pandas); "IQR" = kuantil 25% dan 75%.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from cfbo.optimizers.base import METHOD_IDS

METHOD_ORDER: tuple[str, ...] = tuple(sorted(METHOD_IDS, key=METHOD_IDS.__getitem__))

_EXACT_TOL = 1e-9  # galat relatif yang ditoleransi saat membandingkan dengan optimum eksak


class MetricsError(ValueError):
    """Data tak konsisten untuk dihitung (bukan kesalahan pemakaian)."""


@dataclass(frozen=True)
class Reference:
    """Optimum referensi satu workload (results/reference_optimum.json, M3)."""

    workload: str
    backend: str
    edp: float
    label: str  # "exact" (batas bawah sah) atau "best-known"

    @property
    def log10_edp(self) -> float:
        return math.log10(self.edp)


def load_reference(path: Path | str) -> dict[str, Reference]:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise MetricsError(f"berkas referensi tidak ada: {path}") from None
    except json.JSONDecodeError as exc:
        raise MetricsError(f"{path}: JSON rusak: {exc}") from exc
    if not isinstance(data, list):
        raise MetricsError(f"{path}: harus berisi daftar rekaman")
    out: dict[str, Reference] = {}
    for i, rec in enumerate(data):
        try:
            ref = Reference(
                workload=str(rec["workload"]),
                backend=str(rec["backend"]),
                edp=float(rec["edp"]),
                label=str(rec["label"]),
            )
            logged = rec.get("log10_edp")
        except (KeyError, TypeError, ValueError) as exc:
            raise MetricsError(f"{path}: rekaman {i} tidak lengkap: {exc!r}") from exc
        if not (math.isfinite(ref.edp) and ref.edp > 0):
            raise MetricsError(f"{path}: edp {ref.edp} untuk {ref.workload} harus > 0")
        if logged is not None and not math.isclose(
            float(logged), ref.log10_edp, rel_tol=0, abs_tol=1e-9
        ):
            raise MetricsError(f"{path}: log10_edp {logged} != log10(edp) untuk {ref.workload}")
        if ref.workload in out:
            raise MetricsError(f"{path}: workload ganda {ref.workload!r}")
        out[ref.workload] = ref
    return out


# -------------------------------------------------------------------------- per run
RUN_COLUMNS: tuple[str, ...] = (
    "run_id", "workload", "method", "seed", "backend", "n_evals", "n_valid", "vmr", "vmr_llm",
    "best_edp",
    "best_log10_edp", "first_valid_iter", "n_repair_attempts", "n_repair_valid", "repair_rate",
    "n_fallback", "prompt_tokens_total", "completion_tokens_total", "bo_improved", "gap_log10",
    "gap_rel",
)  # fmt: skip


def _method_rank(name: str) -> int:
    return METHOD_IDS.get(name, len(METHOD_IDS))


def _one(group: pd.DataFrame, col: str, run_id: str) -> object:
    values = group[col].unique()
    if len(values) != 1:
        raise MetricsError(f"{run_id}: kolom {col} bernilai ganda dalam satu run: {list(values)}")
    return values[0]


def _run_row(run_id: str, g: pd.DataFrame, reference: Mapping[str, Reference] | None) -> dict:
    g = g.sort_values("iter")
    workload = str(_one(g, "workload", run_id))
    backend = str(_one(g, "backend", run_id))
    valid = g["valid"].to_numpy(dtype=bool)
    edp = g["edp"].to_numpy(dtype=float)
    n = len(g)
    best = float(np.min(edp[valid])) if valid.any() else math.nan
    first = float(g["iter"].to_numpy()[valid][0]) if valid.any() else math.nan

    rep = g["is_repair"].to_numpy(dtype=bool)
    attempts = int(rep.sum())
    rep_valid = int((rep & valid).sum())

    stage = g["stage"].to_numpy()
    bo_improved: object = pd.NA
    if (stage == "llm").any() and (stage == "bo").any():
        in_llm = valid & (stage == "llm")
        llm_best = float(np.min(edp[in_llm])) if in_llm.any() else math.inf
        overall = best if valid.any() else math.inf
        bo_improved = bool(overall < llm_best)

    gap_log10 = gap_rel = math.nan
    ref = reference.get(workload) if reference else None
    if ref is not None and ref.backend == backend and not math.isnan(best):
        if ref.label == "exact" and best < ref.edp * (1.0 - _EXACT_TOL):
            raise MetricsError(
                f"{run_id}: best EDP {best:.6g} di bawah optimum referensi eksak "
                f"{ref.edp:.6g}; evaluator dan referensi tidak konsisten"
            )
        gap_log10 = math.log10(best) - ref.log10_edp
        gap_rel = best / ref.edp - 1.0

    def _tok(col: str) -> int:
        return int(g[col].fillna(0).astype("int64").sum())

    return {
        "run_id": run_id,
        "workload": workload,
        "method": str(_one(g, "method", run_id)),
        "seed": int(_one(g, "seed", run_id)),  # type: ignore[call-overload]
        "backend": backend,
        "n_evals": n,
        "n_valid": int(valid.sum()),
        "vmr": float(valid.mean()) if n else math.nan,
        "vmr_llm": float(valid[stage == "llm"].mean()) if (stage == "llm").any() else math.nan,
        "best_edp": best,
        "best_log10_edp": math.log10(best) if not math.isnan(best) else math.nan,
        "first_valid_iter": first,
        "n_repair_attempts": attempts,
        "n_repair_valid": rep_valid,
        "repair_rate": rep_valid / attempts if attempts else math.nan,
        "n_fallback": int((g["candidate_source"] == "fallback_random").sum()),
        "prompt_tokens_total": _tok("prompt_tokens"),
        "completion_tokens_total": _tok("completion_tokens"),
        "bo_improved": bo_improved,
        "gap_log10": gap_log10,
        "gap_rel": gap_rel,
    }


def run_metrics(
    evals: pd.DataFrame, reference: Mapping[str, Reference] | None = None
) -> pd.DataFrame:
    """Satu baris per run (kolom `RUN_COLUMNS`), urut (workload, metode, seed)."""
    rows = [_run_row(str(rid), g, reference) for rid, g in evals.groupby("run_id", sort=True)]
    df = pd.DataFrame(rows, columns=list(RUN_COLUMNS))
    if df.empty:
        return df
    df["bo_improved"] = df["bo_improved"].astype("boolean")
    df["_rank"] = df["method"].map(_method_rank)
    df = df.sort_values(["workload", "_rank", "seed"]).drop(columns="_rank")
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------- best-so-far
def best_so_far(evals: pd.DataFrame) -> pd.DataFrame:
    """Format panjang: run_id, workload, method, seed, iter, best_log10_edp (NaN sebelum valid)."""
    parts = []
    for rid, g in evals.groupby("run_id", sort=True):
        g = g.sort_values("iter")
        y = g["log10_edp"].where(g["valid"].astype(bool))  # invalid → NaN
        best = y.cummin().ffill()  # cummin melewati NaN; ffill menyambung iterasi invalid
        parts.append(
            pd.DataFrame(
                {
                    "run_id": rid,
                    "workload": g["workload"].to_numpy(),
                    "method": g["method"].to_numpy(),
                    "seed": g["seed"].to_numpy(),
                    "iter": g["iter"].to_numpy(),
                    "best_log10_edp": best.to_numpy(dtype=float),
                }
            )
        )
    cols = ["run_id", "workload", "method", "seed", "iter", "best_log10_edp"]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)


def convergence_curves(evals: pd.DataFrame) -> pd.DataFrame:
    """Kurva per (workload, metode, iterasi): median dan IQR lintas seed.

    Statistik dihitung hanya atas run yang *sudah* punya titik valid pada iterasi itu;
    `n_no_valid` mencatat berapa run yang belum punya (dan tak ikut dihitung). Bila tak satu pun
    run punya titik valid, median/q25/q75 kosong (NaN), bukan nol.
    """
    bsf = best_so_far(evals)
    cols = ["workload", "method", "iter", "n_runs", "n_no_valid", "median", "q25", "q75"]
    if bsf.empty:
        return pd.DataFrame(columns=cols)
    g = bsf.groupby(["workload", "method", "iter"], sort=False)["best_log10_edp"]
    out = pd.DataFrame(
        {
            "n_runs": g.size(),
            "n_no_valid": g.apply(lambda s: int(s.isna().sum())),
            "median": g.median(),
            "q25": g.quantile(0.25),
            "q75": g.quantile(0.75),
        }
    ).reset_index()
    out["_rank"] = out["method"].map(_method_rank)
    out = out.sort_values(["workload", "_rank", "iter"]).drop(columns="_rank")
    return out[cols].reset_index(drop=True)


# ------------------------------------------------------------------------ ringkasan
def _q(s: pd.Series, q: float) -> float:
    return float(s.quantile(q)) if s.notna().any() else math.nan


def _med(s: pd.Series) -> float:
    return float(s.median()) if s.notna().any() else math.nan


SUMMARY_COLUMNS: tuple[str, ...] = (
    "workload", "method", "n_runs", "n_runs_with_valid", "vmr_median", "vmr_q25", "vmr_q75",
    "vmr_llm_median", "vmr_llm_q25", "vmr_llm_q75",
    "best_edp_median", "best_edp_q25", "best_edp_q75", "best_log10_edp_median",
    "first_valid_iter_median", "repair_attempts", "repair_valid", "repair_rate_pooled",
    "repair_rate_median", "fallback_total", "gap_log10_median", "bo_runs_applicable",
    "bo_runs_improved", "prompt_tokens_total", "completion_tokens_total",
)  # fmt: skip


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Ringkasan per (workload, metode) dari tabel `run_metrics`."""
    rows = []
    for (workload, method), g in runs.groupby(["workload", "method"], sort=False):
        attempts = int(g["n_repair_attempts"].sum())
        rep_valid = int(g["n_repair_valid"].sum())
        bo = g["bo_improved"].dropna().astype(bool)
        rows.append(
            {
                "workload": workload,
                "method": method,
                "n_runs": len(g),
                "n_runs_with_valid": int(g["best_edp"].notna().sum()),
                "vmr_median": _med(g["vmr"]),
                "vmr_q25": _q(g["vmr"], 0.25),
                "vmr_q75": _q(g["vmr"], 0.75),
                "vmr_llm_median": _med(g["vmr_llm"]),
                "vmr_llm_q25": _q(g["vmr_llm"], 0.25),
                "vmr_llm_q75": _q(g["vmr_llm"], 0.75),
                "best_edp_median": _med(g["best_edp"]),
                "best_edp_q25": _q(g["best_edp"], 0.25),
                "best_edp_q75": _q(g["best_edp"], 0.75),
                "best_log10_edp_median": _med(g["best_log10_edp"]),
                "first_valid_iter_median": _med(g["first_valid_iter"]),
                "repair_attempts": attempts,
                "repair_valid": rep_valid,
                "repair_rate_pooled": rep_valid / attempts if attempts else math.nan,
                "repair_rate_median": _med(g["repair_rate"]),
                "fallback_total": int(g["n_fallback"].sum()),
                "gap_log10_median": _med(g["gap_log10"]),
                "bo_runs_applicable": len(bo),
                "bo_runs_improved": int(bo.sum()),
                "prompt_tokens_total": int(g["prompt_tokens_total"].sum()),
                "completion_tokens_total": int(g["completion_tokens_total"].sum()),
            }
        )
    df = pd.DataFrame(rows, columns=list(SUMMARY_COLUMNS))
    if df.empty:
        return df
    df["_rank"] = df["method"].map(_method_rank)
    df = df.sort_values(["workload", "_rank"]).drop(columns="_rank")
    return df.reset_index(drop=True)
