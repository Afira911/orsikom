"""Dasar optimizer (brief §6, §7). Milik Orang 2.

Protocol `Optimizer` didefinisikan di `contracts.py` (kontrak bersama) dan diekspor ulang di
sini. Modul ini juga memegang dua hal yang dipakai semua metode:

- `METHOD_IDS`: indeks metode untuk RNG. Brief hanya menyebut `method_idx`; di sini dipakai
  urutan baris tabel §6 (random=0 ... cf_llm_bo=4).
- `iteration_rng`: RNG per iterasi, `default_rng(SeedSequence([seed, method_idx, iter]))`, agar
  `resume` deterministik. Optimizer menurunkan RNG-nya sendiri dari (seed, method_idx, it)
  karena `Optimizer.propose(state, it)` tidak menerima RNG.
"""

from __future__ import annotations

import numpy as np

from cfbo.contracts import Optimizer

__all__ = ["METHOD_IDS", "Optimizer", "iteration_rng"]

METHOD_IDS: dict[str, int] = {
    "random": 0,
    "vanilla_gp_bo": 1,
    "llm_only": 2,
    "llm_bo_nofb": 3,
    "cf_llm_bo": 4,
}


def iteration_rng(seed: int, method_idx: int, it: int) -> np.random.Generator:
    """RNG deterministik untuk satu iterasi (brief §6)."""
    return np.random.default_rng(np.random.SeedSequence([seed, method_idx, it]))
