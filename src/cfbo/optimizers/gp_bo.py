"""GP-BO dan vanilla GP-BO (brief §6, M6). Milik Orang 2.

Surrogate: GP Matern ν=2,5 isotropik + WhiteKernel, `normalize_y=True`, 3 restart, dilatih pada
encoder 16 fitur (`DesignSpace.encode`). Target titik valid = log10(EDP); target titik invalid =
`y_worst + λ·(0,1 + log10(1 + severity))` dengan `y_worst` terkini (dihitung ulang tiap
iterasi, jadi penalti titik lama ikut naik bila ada titik valid yang lebih buruk). Titik invalid
ikut melatih GP pada kedua mode; yang membedakan mode hanya akuisisinya:

- `use_feasibility=False` (vanilla): EI saja.
- `use_feasibility=True` (nofb, cf): EI × P(valid), P dari RandomForest(100 pohon,
  min_samples_leaf=2, class_weight=balanced); satu kelas → P = 1.

Kandidat: pool `pool_size` (2.000) config belum dicoba dari `DesignSpace.candidates`
(factor-consistent), jadi tidak pernah ada duplikat. Belum ada titik valid → kandidat acak
(`stage="bo"`, `candidate_source="random"`, `surrogate_trained=False`).

RNG: `iteration_rng(seed, method_idx, it)` menghasilkan pool, lalu seed GP dan RF; jadi
`propose(state, it)` murni fungsi dari (seed, method_idx, it, riwayat) dan resume deterministik.

`ConvergenceWarning` dari scikit-learn dihitung ke `convergence_warnings` (kumulatif per
instance; runner menulisnya ke meta.json) dan tidak diteruskan; peringatan lain diteruskan.
Filter peringatan global tidak diubah.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from scipy.stats import norm
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel

from cfbo.contracts import DesignConfig, Proposal, RunState
from cfbo.optimizers.base import METHOD_IDS, iteration_rng
from cfbo.optimizers.random_search import RandomSearch
from cfbo.space import DesignSpace

_SEED_MAX = 2**31 - 1


def penalized_target(severity: float, y_worst: float, penalty_lambda: float = 1.5) -> float:
    """Target GP untuk titik invalid: y_worst + λ·(0,1 + log10(1 + severity))."""
    return y_worst + penalty_lambda * (0.1 + math.log10(1.0 + severity))


def training_targets(
    state: RunState, penalty_lambda: float = 1.5
) -> tuple[list[DesignConfig], np.ndarray, np.ndarray]:
    """(config, target y, mask valid) untuk seluruh riwayat. Perlu minimal satu titik valid."""
    y_worst = state.y_worst
    if y_worst is None:
        raise ValueError("training_targets memerlukan minimal satu titik valid")
    cfgs: list[DesignConfig] = []
    y: list[float] = []
    valid: list[bool] = []
    for step in state.history:
        r = step.result
        cfgs.append(step.proposal.cfg)
        valid.append(r.valid)
        if r.valid:
            assert r.edp is not None  # invarian EvalResult
            y.append(math.log10(r.edp))
        else:
            y.append(penalized_target(r.violation_severity, y_worst, penalty_lambda))
    return cfgs, np.asarray(y, dtype=np.float64), np.asarray(valid, dtype=bool)


def expected_improvement(
    mean: np.ndarray, std: np.ndarray, y_best: float, xi: float = 0.01
) -> np.ndarray:
    """EI minimisasi: E[max(y_best − ξ − Y, 0)], Y ~ N(mean, std²). std = 0 → bagian positif."""
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    improvement = y_best - xi - mean
    ei = np.maximum(improvement, 0.0)
    pos = std > 0.0
    z = improvement[pos] / std[pos]
    ei[pos] = improvement[pos] * norm.cdf(z) + std[pos] * norm.pdf(z)
    return np.maximum(ei, 0.0)


def acquisition(ei: np.ndarray, p_valid: np.ndarray | None) -> np.ndarray:
    """EI (vanilla) atau EI × P(valid) (constrained)."""
    return ei if p_valid is None else ei * p_valid


class GPBOOptimizer:
    """Satu langkah BO per `propose` (lihat docstring modul). Tidak mengurus tahap inisialisasi."""

    def __init__(
        self,
        space: DesignSpace,
        seed: int,
        method_idx: int,
        *,
        use_feasibility: bool,
        pool_size: int = 2000,
        ei_xi: float = 0.01,
        penalty_lambda: float = 1.5,
    ) -> None:
        if pool_size < 1:
            raise ValueError("pool_size harus >= 1")
        if ei_xi < 0:
            raise ValueError("ei_xi harus >= 0")
        if penalty_lambda <= 0:
            raise ValueError("penalty_lambda harus > 0")
        self._space = space
        self._seed = seed
        self._method_idx = method_idx
        self.use_feasibility = use_feasibility
        self._pool_size = pool_size
        self._xi = ei_xi
        self._lambda = penalty_lambda
        self._random = RandomSearch(space, seed, method_idx, stage="bo")
        self.convergence_warnings = 0

    @contextmanager
    def _track_warnings(self) -> Iterator[None]:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            yield
        for w in caught:
            if issubclass(w.category, ConvergenceWarning):
                self.convergence_warnings += 1
            else:
                warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)

    def propose(self, state: RunState, it: int) -> Proposal:
        if state.y_worst is None:  # belum ada titik valid: kandidat acak (brief §6)
            return self._random.propose(state, it)
        space = self._space
        n_pool = min(self._pool_size, space.size() - len(state.tried_hashes))
        if n_pool <= 0:
            raise RuntimeError("ruang desain habis: tidak ada kandidat baru untuk pool")
        rng = iteration_rng(self._seed, self._method_idx, it)
        pool = space.candidates(n_pool, rng, exclude=state.tried_hashes)
        gp_seed = int(rng.integers(_SEED_MAX))
        rf_seed = int(rng.integers(_SEED_MAX))

        cfgs, y, valid = training_targets(state, self._lambda)
        x_train = space.encode(cfgs)
        x_pool = space.encode(pool)
        with self._track_warnings():
            gp = GaussianProcessRegressor(
                kernel=Matern(length_scale=1.0, nu=2.5) + WhiteKernel(noise_level=1.0),
                normalize_y=True,
                n_restarts_optimizer=3,
                random_state=gp_seed,
            )
            gp.fit(x_train, y)
            mean, std = gp.predict(x_pool, return_std=True)
        ei = expected_improvement(mean, std, float(y[valid].min()), self._xi)
        p_valid = self._p_valid(x_train, valid, x_pool, rf_seed) if self.use_feasibility else None
        best = int(np.argmax(acquisition(ei, p_valid)))
        return Proposal(
            cfg=pool[best],
            stage="bo",
            candidate_source="gp",
            predicted_log_edp=float(mean[best]),
            predicted_p_valid=None if p_valid is None else float(p_valid[best]),
            surrogate_trained=True,
        )

    @staticmethod
    def _p_valid(
        x_train: np.ndarray, valid: np.ndarray, x_pool: np.ndarray, rf_seed: int
    ) -> np.ndarray:
        if valid.all() or not valid.any():  # satu kelas: P = 1
            return np.ones(len(x_pool))
        forest = RandomForestClassifier(
            n_estimators=100,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=rf_seed,
            n_jobs=1,
        )
        forest.fit(x_train, valid)
        col = list(forest.classes_).index(True)
        return np.clip(forest.predict_proba(x_pool)[:, col], 0.0, 1.0)


class VanillaGPBO:
    """`vanilla_gp_bo`: `n_init` kandidat acak (stage `init`) lalu GP-EI tanpa kelayakan."""

    def __init__(
        self,
        space: DesignSpace,
        seed: int,
        *,
        n_init: int,
        pool_size: int,
        ei_xi: float,
        penalty_lambda: float,
    ) -> None:
        if n_init < 1:
            raise ValueError("n_init harus >= 1")
        method_idx = METHOD_IDS["vanilla_gp_bo"]
        self._n_init = n_init
        self._init = RandomSearch(space, seed, method_idx, stage="init")
        self._gp = GPBOOptimizer(
            space,
            seed,
            method_idx,
            use_feasibility=False,
            pool_size=pool_size,
            ei_xi=ei_xi,
            penalty_lambda=penalty_lambda,
        )

    @property
    def convergence_warnings(self) -> int:
        return self._gp.convergence_warnings

    def propose(self, state: RunState, it: int) -> Proposal:
        if it <= self._n_init:
            return self._init.propose(state, it)
        return self._gp.propose(state, it)
