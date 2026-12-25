"""Uji statistik (brief §7, M9): Wilcoxon signed-rank berpasangan + koreksi Holm. Milik Orang 1.

Unit berpasangan = (workload, seed): metode A dan B dijalankan pada workload dan seed yang
sama, jadi tiap pasangan satu selisih. Dengan 2 workload × 10 seed ada 20 pasangan.

Keputusan desain (untuk ditinjau; brief hanya menyebut "Wilcoxon + Holm" dan uji utama RQ1):

- Pasangan dengan nilai kosong di salah satu sisi (mis. run tanpa titik valid, atau laju repair
  tak terdefinisi) dibuang dan dihitung di `n_dropped`; tidak ada imputasi.
- Holm dihitung per *keluarga* hipotesis (RQ1, RQ2), bukan atas semua uji sekaligus. Uji yang
  hasilnya NaN (tak ada pasangan) tidak dihitung dalam ukuran keluarga.
- Uji default dua sisi: hipotesis boleh gagal (brief §1) dan arah tidak boleh dipilih setelah
  melihat data. `alternative` dapat diubah per `Comparison` bila arahnya didaftarkan lebih dulu.
- `scipy.stats.wilcoxon` (method="auto"): eksak untuk n ≤ 50 tanpa seri/nol, selain itu
  pendekatan normal. Selisih nol dibuang oleh scipy (zero_method="wilcox").
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

from cfbo.analysis.metrics import METHOD_ORDER

ALTERNATIVES = ("two-sided", "less", "greater")
METRICS = ("best_log10_edp", "vmr", "vmr_llm", "repair_rate", "first_valid_iter", "gap_log10")


class StatsError(ValueError):
    """Permintaan uji tidak valid (metrik/metode tak dikenal, p di luar [0,1], dst.)."""


# ------------------------------------------------------------------------------ Holm
def holm(p_values: Sequence[float]) -> list[float]:
    """Koreksi Holm–Bonferroni. Urutan keluaran = urutan masukan; NaN dikecualikan dari m."""
    p = [float(x) for x in p_values]
    for x in p:
        if not math.isnan(x) and not 0.0 <= x <= 1.0:
            raise StatsError(f"p-value {x} di luar [0, 1]")
    order = sorted((i for i, x in enumerate(p) if not math.isnan(x)), key=lambda i: p[i])
    m = len(order)
    adjusted = [math.nan] * len(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])  # menjaga monotonisitas
        adjusted[i] = min(1.0, running)
    return adjusted


# -------------------------------------------------------------------------- Wilcoxon
@dataclass(frozen=True)
class WilcoxonResult:
    n_pairs: int
    n_dropped: int
    statistic: float
    p_value: float
    median_a: float
    median_b: float
    median_diff: float  # median(a − b) atas pasangan yang dipakai


def paired_wilcoxon(
    a: pd.Series, b: pd.Series, *, alternative: str = "two-sided"
) -> WilcoxonResult:
    """Wilcoxon berpasangan a vs b. Indeks (workload, seed) menentukan pasangan, bukan urutan."""
    if alternative not in ALTERNATIVES:
        raise StatsError(f"alternative {alternative!r} harus salah satu dari {ALTERNATIVES}")
    if a.index.has_duplicates or b.index.has_duplicates:
        raise StatsError("indeks (workload, seed) ganda: satu metode punya dua nilai per pasangan")
    both = pd.concat({"a": a.astype(float), "b": b.astype(float)}, axis=1)
    usable = both.dropna()
    n_pairs, n_dropped = len(usable), len(both) - len(usable)
    if n_pairs == 0:
        nan = math.nan
        return WilcoxonResult(0, n_dropped, nan, nan, nan, nan, nan)
    diff = (usable["a"] - usable["b"]).to_numpy()
    med = (
        float(usable["a"].median()),
        float(usable["b"].median()),
        float(np.median(diff)),
    )
    if not np.any(diff != 0):
        stat, p = 0.0, 1.0  # semua selisih nol: tak ada bukti perbedaan
    else:
        res = sps.wilcoxon(diff, alternative=alternative)
        stat, p = float(res.statistic), float(res.pvalue)
    return WilcoxonResult(n_pairs, n_dropped, stat, p, *med)


# ------------------------------------------------------------------------- rencana
@dataclass(frozen=True)
class Comparison:
    family: str  # keluarga Holm, mis. "RQ1"
    metric: str
    a: str
    b: str
    primary: bool = False
    alternative: str = "two-sided"


def default_comparisons() -> list[Comparison]:
    """Rencana uji yang didaftarkan sebelum melihat data (brief §7).

    RQ1: apakah diagnosis terstruktur membantu? cf_llm_bo vs llm_bo_nofb pada repair rate dan VMR
    tahap LLM (uji utama). VMR seluruh evaluasi hanya sekunder dan punya keluarga Holm sendiri,
    agar tidak memperberat koreksi uji utama. RQ2: apakah cf_llm_bo menemukan EDP valid lebih
    rendah? Melawan tiap pembanding.
    """
    plan = [
        Comparison("RQ1", "repair_rate", "cf_llm_bo", "llm_bo_nofb", primary=True),
        Comparison("RQ1", "vmr_llm", "cf_llm_bo", "llm_bo_nofb", primary=True),
        Comparison("RQ1-sekunder", "vmr", "cf_llm_bo", "llm_bo_nofb"),
    ]
    plan += [
        Comparison("RQ2", "best_log10_edp", "cf_llm_bo", m)
        for m in ("random", "vanilla_gp_bo", "llm_only", "llm_bo_nofb")
    ]
    return plan


COMPARE_COLUMNS: tuple[str, ...] = (
    "family", "metric", "a", "b", "primary", "alternative", "n_pairs", "n_dropped", "median_a",
    "median_b", "median_diff", "statistic", "p_raw", "p_holm", "significant",
)  # fmt: skip


def compare(
    runs: pd.DataFrame, comparisons: Sequence[Comparison], *, alpha: float = 0.05
) -> pd.DataFrame:
    """Jalankan semua perbandingan atas tabel `run_metrics`; Holm per keluarga."""
    rows: list[dict[str, object]] = []
    known = set(runs["method"]) if "method" in runs else set()
    for c in comparisons:
        if c.metric not in METRICS or c.metric not in runs.columns:
            raise StatsError(f"metrik {c.metric!r} tidak dikenal atau tak ada di tabel run")
        for m in (c.a, c.b):
            if m not in known:
                raise StatsError(f"metode {m!r} tidak ada di data (ada: {sorted(known)})")
        key = ["workload", "seed"]
        sa = runs[runs["method"] == c.a].set_index(key)[c.metric]
        sb = runs[runs["method"] == c.b].set_index(key)[c.metric]
        r = paired_wilcoxon(sa, sb, alternative=c.alternative)
        rows.append(
            {
                "family": c.family, "metric": c.metric, "a": c.a, "b": c.b,
                "primary": c.primary, "alternative": c.alternative, "n_pairs": r.n_pairs,
                "n_dropped": r.n_dropped, "median_a": r.median_a, "median_b": r.median_b,
                "median_diff": r.median_diff, "statistic": r.statistic, "p_raw": r.p_value,
            }
        )  # fmt: skip
    df = pd.DataFrame(
        rows, columns=[c for c in COMPARE_COLUMNS if c not in ("p_holm", "significant")]
    )
    if df.empty:
        return pd.DataFrame(columns=list(COMPARE_COLUMNS))
    df["p_holm"] = math.nan
    for _, idx in df.groupby("family", sort=False).groups.items():
        df.loc[idx, "p_holm"] = holm(df.loc[idx, "p_raw"].tolist())
    df["significant"] = (df["p_holm"] < alpha).fillna(False).astype(bool)
    return df[list(COMPARE_COLUMNS)].reset_index(drop=True)


__all__ = [
    "ALTERNATIVES",
    "METHOD_ORDER",
    "METRICS",
    "Comparison",
    "StatsError",
    "WilcoxonResult",
    "compare",
    "default_comparisons",
    "holm",
    "paired_wilcoxon",
]
