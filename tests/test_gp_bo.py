"""Tes optimizers/gp_bo.py (M6): penalti, EI, constrained, vanilla, determinisme, resume."""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor

from cfbo.contracts import (
    ArchSpec,
    DesignConfig,
    Diagnostic,
    EvalResult,
    Proposal,
    RunState,
    Workload,
    violation_severity,
)
from cfbo.optimizers.base import METHOD_IDS
from cfbo.optimizers.gp_bo import (
    GPBOOptimizer,
    VanillaGPBO,
    acquisition,
    expected_improvement,
    penalized_target,
    training_targets,
)
from cfbo.optimizers.random_search import RandomSearch
from cfbo.runner import GitInfo, GpSettings, RunSpec, build_optimizer, run_dir_for, run_one
from cfbo.space import DesignSpace
from tests.fakes import FakeEvaluator

POOL = 300  # pool kecil agar tes cepat; nilai brief (2.000) diuji lewat konfigurasi
NOW = "2026-12-19T00:00:00Z"


@pytest.fixture
def space(resnet: Workload, arch: ArchSpec) -> DesignSpace:
    return DesignSpace(resnet, arch)


def _diag(excess: float) -> Diagnostic:
    return Diagnostic(
        code="L1_RF_OVERFLOW", level="L1_RF", tensor="A", required=1.0 + excess, capacity=1.0,
        unit="B", excess_ratio=excess, breakdown=None, raw_message=None,
    )  # fmt: skip


def _valid(edp: float) -> EvalResult:
    return EvalResult(
        valid=True, diagnostics=[], violation_severity=0.0, energy_uj=1.0, latency_cycles=edp,
        area_mm2=1.0, edp=edp, backend="t", eval_time_s=0.0,
    )  # fmt: skip


def _invalid(excess: float) -> EvalResult:
    d = _diag(excess)
    return EvalResult(
        valid=False, diagnostics=[d], violation_severity=violation_severity([d]), backend="t",
        eval_time_s=0.0,
    )  # fmt: skip


def _state(space: DesignSpace, results: list[EvalResult], seed: int = 0) -> RunState:
    rng = np.random.default_rng(seed)
    state = RunState()
    for cfg, res in zip(space.candidates(len(results), rng), results, strict=True):
        state.add(Proposal(cfg=cfg, stage="init", candidate_source="random"), res)
    return state


class SmoothEvaluator:
    """Fungsi sintetis halus atas encoder: log10 EDP kuadratik terhadap titik target.

    Invalid bila fitur b_l1 (indeks 14) melewati 0,75, dengan diagnosis nyata. Optimum valid
    ada di dalam wilayah valid. Berbeda dari FakeEvaluator (berbasis hash, tanpa struktur) yang
    tak dapat dipelajari GP sama sekali.
    """

    name = "smooth"
    TARGET = np.array([0.3, 0.7, 0.2, 0.5, 0.4, 0.6, 0, 0, 0, 0, 0, 0, 0.8, 0.3, 0.3, 0.6])

    def __init__(self, space: DesignSpace) -> None:
        self.space = space

    def evaluate(self, cfg: DesignConfig) -> EvalResult:
        x = self.space.encode([cfg])[0]
        if x[14] > 0.75:
            return _invalid(4.0 * (x[14] - 0.75))
        cont = [0, 1, 2, 3, 4, 5, 12, 13, 14, 15]
        log_edp = 2.0 + 6.0 * float(np.sum((x[cont] - self.TARGET[cont]) ** 2))
        return _valid(10.0**log_edp)


def _loop(opt: Any, evaluator: Any, n: int, state: RunState | None = None) -> RunState:
    state = state if state is not None else RunState()
    for it in range(len(state.history) + 1, n + 1):
        p = opt.propose(state, it)
        state.add(p, evaluator.evaluate(p.cfg))
    return state


def _best(state: RunState) -> float:
    return min(math.log10(s.result.edp) for s in state.history if s.result.valid)


# ------------------------------------------------------------------------------ penalti
def test_penalized_target_values_by_hand() -> None:
    # y_worst + 1,5 * (0,1 + log10(1 + severity))
    assert penalized_target(0.0, 2.0, 1.5) == pytest.approx(2.15)  # 2 + 1,5*0,1
    assert penalized_target(9.0, 2.0, 1.5) == pytest.approx(3.65)  # log10(10) = 1
    assert penalized_target(99.0, 2.0, 1.5) == pytest.approx(5.15)  # log10(100) = 2


def test_penalty_is_above_y_worst_and_grows_logarithmically() -> None:
    sev = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    ys = [penalized_target(s, 3.0, 1.5) for s in sev]
    assert all(y > 3.0 for y in ys)
    assert ys == sorted(ys) and len(set(ys)) == len(ys)  # naik ketat
    # logaritmik: kenaikan x10 pada severity besar ≈ konstan (λ), bukan x10 pada penalti
    assert penalized_target(999.0, 3.0, 1.5) - penalized_target(99.0, 3.0, 1.5) == pytest.approx(
        1.5
    )
    assert ys[-1] - ys[-2] < 2.0  # severity x10 (100 -> 1000) hanya menambah ≈ λ, bukan x10


def test_penalty_scales_with_lambda() -> None:
    assert penalized_target(9.0, 2.0, 3.0) - 2.0 == pytest.approx(
        2 * (penalized_target(9.0, 2.0, 1.5) - 2.0)
    )


def test_training_targets_valid_log10_and_invalid_penalised(space: DesignSpace) -> None:
    state = _state(space, [_valid(1e2), _valid(1e5), _invalid(9.0)])
    cfgs, y, valid = training_targets(state, 1.5)
    assert [c.config_hash() for c in cfgs] == [s.proposal.cfg.config_hash() for s in state.history]
    assert y.tolist() == pytest.approx([2.0, 5.0, 5.0 + 1.5 * (0.1 + 1.0)])  # y_worst = 5
    assert valid.tolist() == [True, True, False]


def test_penalty_uses_current_y_worst_retroactively(space: DesignSpace) -> None:
    state = _state(space, [_valid(1e2), _invalid(9.0)])
    assert training_targets(state, 1.5)[1][1] == pytest.approx(2.0 + 1.65)
    rng = np.random.default_rng(99)
    extra = space.candidates(1, rng, exclude=state.tried_hashes)[0]
    state.add(Proposal(cfg=extra, stage="bo", candidate_source="gp"), _valid(1e7))
    assert training_targets(state, 1.5)[1][1] == pytest.approx(7.0 + 1.65)  # y_worst naik ke 7


def test_training_targets_requires_a_valid_point(space: DesignSpace) -> None:
    with pytest.raises(ValueError, match="valid"):
        training_targets(_state(space, [_invalid(1.0), _invalid(2.0)]), 1.5)


# ------------------------------------------------------------------------------ EI dan akuisisi
def test_expected_improvement_by_hand() -> None:
    one = np.array([1.0])
    # mean = y_best, std = 1, xi = 0: z = 0 -> EI = phi(0) = 0,3989423
    assert expected_improvement(one, one, 1.0, 0.0)[0] == pytest.approx(0.3989423, abs=1e-6)
    # xi = 0,01: z = -0,01 -> EI = -0,01*Phi(-0,01) + phi(-0,01) = 0,393962
    assert expected_improvement(one, one, 1.0, 0.01)[0] == pytest.approx(0.393962, abs=1e-5)


def test_expected_improvement_zero_std_is_positive_part() -> None:
    zero = np.zeros(3)
    mean = np.array([0.5, 0.9, 2.0])
    ei = expected_improvement(mean, zero, 1.0, 0.1)
    assert ei.tolist() == pytest.approx([0.4, 0.0, 0.0])


def test_expected_improvement_monotone_in_mean_and_std() -> None:
    lower_mean = expected_improvement(np.array([0.0, 1.0]), np.array([1.0, 1.0]), 1.0, 0.01)
    assert lower_mean[0] > lower_mean[1]
    more_std = expected_improvement(np.array([1.5, 1.5]), np.array([0.5, 2.0]), 1.0, 0.01)
    assert more_std[1] > more_std[0]
    assert np.all(expected_improvement(np.array([-3.0, 4.0]), np.array([0.2, 0.2]), 1.0, 0.01) >= 0)


def test_acquisition_is_ei_times_p_valid() -> None:
    ei = np.array([1.0, 2.0, 3.0])
    assert acquisition(ei, None).tolist() == [1.0, 2.0, 3.0]
    assert acquisition(ei, np.array([1.0, 0.5, 0.1])).tolist() == pytest.approx([1.0, 1.0, 0.3])


# ------------------------------------------------------------------------------ kasus tepi
def test_without_any_valid_point_proposes_random_candidate(space: DesignSpace) -> None:
    state = _state(space, [_invalid(1.0), _invalid(2.0), _invalid(0.5)])
    for use_f in (False, True):
        opt = GPBOOptimizer(
            space, 7, METHOD_IDS["cf_llm_bo"], use_feasibility=use_f, pool_size=POOL
        )
        p = opt.propose(state, 4)
        assert p.stage == "bo" and p.candidate_source == "random"
        assert p.surrogate_trained is False
        assert p.predicted_log_edp is None and p.predicted_p_valid is None
        assert p.cfg.config_hash() not in state.tried_hashes


def test_empty_state_does_not_error(space: DesignSpace) -> None:
    p = GPBOOptimizer(space, 1, 1, use_feasibility=False, pool_size=POOL).propose(RunState(), 1)
    assert p.candidate_source == "random" and p.surrogate_trained is False


def test_single_valid_point_is_enough_for_gp(space: DesignSpace) -> None:
    state = _state(space, [_valid(1e4)])
    p = GPBOOptimizer(space, 3, 1, use_feasibility=False, pool_size=POOL).propose(state, 2)
    assert p.candidate_source == "gp" and p.surrogate_trained is True
    assert p.predicted_log_edp is not None and math.isfinite(p.predicted_log_edp)


def test_single_class_all_valid_gives_p_valid_one(space: DesignSpace) -> None:
    state = _state(space, [_valid(1e3), _valid(1e4), _valid(1e5), _valid(5e3)])
    p = GPBOOptimizer(space, 3, 4, use_feasibility=True, pool_size=POOL).propose(state, 5)
    assert p.candidate_source == "gp" and p.predicted_p_valid == 1.0


def test_two_classes_gives_probability_in_unit_interval(space: DesignSpace) -> None:
    state = _state(space, [_valid(1e3), _invalid(1.0), _valid(1e4), _invalid(3.0), _valid(2e4)])
    p = GPBOOptimizer(space, 3, 4, use_feasibility=True, pool_size=POOL).propose(state, 6)
    assert p.predicted_p_valid is not None and 0.0 <= p.predicted_p_valid <= 1.0


def test_vanilla_mode_has_no_feasibility_probability(space: DesignSpace) -> None:
    state = _state(space, [_valid(1e3), _invalid(1.0), _valid(1e4), _invalid(3.0)])
    p = GPBOOptimizer(space, 3, 1, use_feasibility=False, pool_size=POOL).propose(state, 5)
    assert p.predicted_p_valid is None and p.surrogate_trained is True


# ------------------------------------------------------------------- kandidat dan determinisme
def test_pool_has_requested_size_and_excludes_tried(
    space: DesignSpace, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = _state(space, [_valid(1e3), _valid(1e4), _invalid(2.0)])
    calls: list[tuple[int, frozenset[str]]] = []
    real = space.candidates

    def spy(n: int, rng: Any, exclude: Any = None) -> list[DesignConfig]:
        calls.append((n, frozenset(exclude)))
        return real(n, rng, exclude)

    monkeypatch.setattr(space, "candidates", spy)
    GPBOOptimizer(space, 3, 1, use_feasibility=False, pool_size=123).propose(state, 4)
    assert calls[0] == (123, state.tried_hashes)


def test_no_duplicates_across_a_whole_run(space: DesignSpace) -> None:
    ev = SmoothEvaluator(space)
    for use_f in (False, True):
        opt = GPBOOptimizer(space, 5, 3, use_feasibility=use_f, pool_size=POOL)
        state = _loop(RandomSearch(space, 5, 1, stage="init"), ev, 5)
        state = _loop(opt, ev, 20, state)
        hashes = [s.proposal.cfg.config_hash() for s in state.history]
        assert len(set(hashes)) == len(hashes) == 20


def test_deterministic_per_seed_and_iteration(space: DesignSpace) -> None:
    ev = SmoothEvaluator(space)
    start = _loop(RandomSearch(space, 5, 1, stage="init"), ev, 6)

    def run(seed: int) -> list[str]:
        opt = GPBOOptimizer(space, seed, 1, use_feasibility=True, pool_size=POOL)
        st = _loop(RandomSearch(space, 5, 1, stage="init"), ev, 6)
        st = _loop(opt, ev, 12, st)
        return [s.proposal.cfg.config_hash() for s in st.history]

    assert run(5) == run(5)
    assert run(5) != run(6)
    opt = GPBOOptimizer(space, 5, 1, use_feasibility=True, pool_size=POOL)
    assert opt.propose(start, 7) == opt.propose(start, 7)  # tak bergantung riwayat pemanggilan


def test_method_idx_changes_the_stream(space: DesignSpace) -> None:
    state = _loop(RandomSearch(space, 5, 1, stage="init"), SmoothEvaluator(space), 6)
    a = GPBOOptimizer(space, 5, 3, use_feasibility=True, pool_size=POOL).propose(state, 7)
    b = GPBOOptimizer(space, 5, 4, use_feasibility=True, pool_size=POOL).propose(state, 7)
    assert a.cfg != b.cfg


def test_pool_exhaustion_fails_loudly(space: DesignSpace, monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state(space, [_valid(1e3), _invalid(1.0)])
    monkeypatch.setattr(space, "size", lambda: 2)
    opt = GPBOOptimizer(space, 1, 1, use_feasibility=False, pool_size=POOL)
    with pytest.raises(RuntimeError, match="habis"):
        opt.propose(state, 3)


def test_pool_differs_across_iterations(space: DesignSpace, monkeypatch: pytest.MonkeyPatch):
    """RNG per iterasi: pool tiap iterasi diundi dari aliran berbeda, bukan pool yang sama."""
    state = _state(space, [_valid(1e3), _valid(1e4), _invalid(2.0)])
    pools: list[set[str]] = []
    real = space.candidates

    def spy(n: int, rng: Any, exclude: Any = None) -> list[DesignConfig]:
        out = real(n, rng, exclude)
        pools.append({c.config_hash() for c in out})
        return out

    monkeypatch.setattr(space, "candidates", spy)
    opt = GPBOOptimizer(space, 3, 1, use_feasibility=False, pool_size=POOL)
    opt.propose(state, 4)
    opt.propose(state, 5)
    assert len(pools) == 2 and pools[0] != pools[1]
    assert len(pools[0] & pools[1]) < POOL // 10  # hampir tidak beririsan


def test_gp_is_configured_as_in_the_brief(space: DesignSpace, monkeypatch: pytest.MonkeyPatch):
    from sklearn.gaussian_process.kernels import Matern, Sum, WhiteKernel

    seen: list[Any] = []
    real_fit = GaussianProcessRegressor.fit

    def spy_fit(self: Any, X: Any, y: Any) -> Any:
        seen.append((self.kernel, self.normalize_y, self.n_restarts_optimizer))
        return real_fit(self, X, y)

    monkeypatch.setattr(GaussianProcessRegressor, "fit", spy_fit)
    state = _state(space, [_valid(1e3), _invalid(1.0), _valid(1e4)])
    GPBOOptimizer(space, 3, 1, use_feasibility=False, pool_size=POOL).propose(state, 4)
    ((kernel, normalize_y, restarts),) = seen
    assert isinstance(kernel, Sum)
    assert isinstance(kernel.k1, Matern) and kernel.k1.nu == 2.5
    assert np.ndim(kernel.k1.length_scale) == 0  # isotropik: satu length-scale
    assert isinstance(kernel.k2, WhiteKernel)
    assert normalize_y is True and restarts == 3


def test_random_forest_is_configured_as_in_the_brief(
    space: DesignSpace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sklearn.ensemble import RandomForestClassifier

    seen: list[dict[str, Any]] = []
    real_fit = RandomForestClassifier.fit

    def spy_fit(self: Any, X: Any, y: Any, *a: Any, **k: Any) -> Any:
        seen.append(self.get_params())
        return real_fit(self, X, y, *a, **k)

    monkeypatch.setattr(RandomForestClassifier, "fit", spy_fit)
    state = _state(space, [_valid(1e3), _invalid(1.0), _valid(1e4), _invalid(3.0), _valid(2e4)])
    GPBOOptimizer(space, 3, 4, use_feasibility=True, pool_size=POOL).propose(state, 6)
    (params,) = seen
    assert params["n_estimators"] == 100
    assert params["min_samples_leaf"] == 2
    assert params["class_weight"] == "balanced"


# --------------------------------------------------------------------- ConvergenceWarning
def test_convergence_warnings_are_counted_not_silenced_globally(
    space: DesignSpace, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_fit = GaussianProcessRegressor.fit

    def noisy_fit(self: Any, X: Any, y: Any) -> Any:
        out = real_fit(self, X, y)
        warnings.warn("tidak konvergen", ConvergenceWarning, stacklevel=1)
        warnings.warn("tidak konvergen lagi", ConvergenceWarning, stacklevel=1)
        warnings.warn("peringatan lain", UserWarning, stacklevel=1)
        return out

    state = _state(space, [_valid(1e3), _invalid(1.0), _valid(1e4)])
    # garis dasar: scikit-learn sendiri dapat mengeluarkan ConvergenceWarning asli pada data ini
    baseline_opt = GPBOOptimizer(space, 3, 1, use_feasibility=False, pool_size=POOL)
    baseline_opt.propose(state, 4)
    natural = baseline_opt.convergence_warnings

    monkeypatch.setattr(GaussianProcessRegressor, "fit", noisy_fit)
    opt = GPBOOptimizer(space, 3, 1, use_feasibility=False, pool_size=POOL)
    assert opt.convergence_warnings == 0
    filters_before = list(warnings.filters)
    with pytest.warns(UserWarning, match="peringatan lain"):  # peringatan lain tetap diteruskan
        opt.propose(state, 4)
    assert opt.convergence_warnings == natural + 2
    assert list(warnings.filters) == filters_before  # filter global tak diubah
    with pytest.warns(UserWarning):
        opt.propose(state, 4)
    assert opt.convergence_warnings == 2 * (natural + 2)  # kumulatif


def test_no_warning_count_when_gp_is_not_fitted(space: DesignSpace) -> None:
    opt = GPBOOptimizer(space, 1, 1, use_feasibility=False, pool_size=POOL)
    opt.propose(RunState(), 1)
    assert opt.convergence_warnings == 0


# -------------------------------------------------------------------------------- vanilla
def test_vanilla_stages_init_then_bo(space: DesignSpace) -> None:
    opt = VanillaGPBO(space, 11, n_init=6, pool_size=POOL, ei_xi=0.01, penalty_lambda=1.5)
    state = _loop(opt, SmoothEvaluator(space), 14)
    stages = [(s.proposal.stage, s.proposal.candidate_source) for s in state.history]
    assert stages[:6] == [("init", "random")] * 6
    assert all(st == "bo" for st, _ in stages[6:])
    assert any(src == "gp" for _, src in stages[6:])
    assert all(s.proposal.predicted_p_valid is None for s in state.history)  # EI saja


def test_vanilla_is_deterministic_and_never_repeats(space: DesignSpace) -> None:
    def run() -> list[str]:
        opt = VanillaGPBO(space, 2, n_init=5, pool_size=POOL, ei_xi=0.01, penalty_lambda=1.5)
        st = _loop(opt, SmoothEvaluator(space), 15)
        return [s.proposal.cfg.config_hash() for s in st.history]

    a = run()
    assert a == run() and len(set(a)) == 15


def test_vanilla_exposes_convergence_warnings(space: DesignSpace) -> None:
    opt = VanillaGPBO(space, 2, n_init=3, pool_size=POOL, ei_xi=0.01, penalty_lambda=1.5)
    assert opt.convergence_warnings == 0
    _loop(opt, SmoothEvaluator(space), 8)
    assert isinstance(opt.convergence_warnings, int) and opt.convergence_warnings >= 0


# --------------------------------------------------- uji kewarasan: GP lebih baik dari acak
def test_gp_bo_beats_random_on_a_smooth_function(space: DesignSpace) -> None:
    """Uji kewarasan (bukan klaim paper): rata-rata best log10 EDP atas 5 seed."""
    ev = SmoothEvaluator(space)
    gp_best, rnd_best = [], []
    for seed in (1, 2, 3, 4, 5):
        vanilla = VanillaGPBO(space, seed, n_init=8, pool_size=POOL, ei_xi=0.01, penalty_lambda=1.5)
        gp_best.append(_best(_loop(vanilla, ev, 30)))
        rnd_best.append(_best(_loop(RandomSearch(space, seed, 0), ev, 30)))
    assert np.mean(gp_best) < np.mean(rnd_best)


def test_constrained_gp_also_beats_random_on_a_smooth_function(space: DesignSpace) -> None:
    ev = SmoothEvaluator(space)
    cons_best, rnd_best = [], []
    for seed in (1, 2, 3):  # 3 seed: tambahan di luar brief, demi kecepatan
        init = _loop(RandomSearch(space, seed, 4, stage="llm"), ev, 8)
        opt = GPBOOptimizer(space, seed, 4, use_feasibility=True, pool_size=POOL)
        cons_best.append(_best(_loop(opt, ev, 30, init)))
        rnd_best.append(_best(_loop(RandomSearch(space, seed, 0), ev, 30)))
    assert np.mean(cons_best) < np.mean(rnd_best)


# ------------------------------------------------------------------ runner dan registrasi
def _vanilla_spec(resnet: Workload, arch: ArchSpec, **over: Any) -> RunSpec:
    kw: dict[str, Any] = {
        "exp_id": "m6", "method": "vanilla_gp_bo", "workload": resnet, "arch": arch, "seed": 42,
        "budget": 14, "backend": "fake", "vanilla_n_init": 5,
        "gp": GpSettings(pool_size=200, ei_xi=0.01, penalty_lambda=1.5),
    }  # fmt: skip
    kw.update(over)
    return RunSpec(**kw)


def test_build_optimizer_registers_vanilla(space: DesignSpace, resnet: Workload, arch: ArchSpec):
    opt = build_optimizer(_vanilla_spec(resnet, arch), space)
    assert isinstance(opt, VanillaGPBO)


@pytest.mark.parametrize("missing", ["gp", "vanilla_n_init"])
def test_build_optimizer_vanilla_needs_its_settings(
    space: DesignSpace, resnet: Workload, arch: ArchSpec, missing: str
) -> None:
    with pytest.raises(ValueError, match=missing):
        build_optimizer(_vanilla_spec(resnet, arch, **{missing: None}), space)


def test_vanilla_resume_is_byte_identical_through_csv(
    resnet: Workload, arch: ArchSpec, tmp_path: Path
) -> None:
    """GP + RNG per iterasi harus tetap deterministik setelah state dibangun ulang dari CSV."""
    spec = _vanilla_spec(resnet, arch)
    space = DesignSpace(resnet, arch)
    kw: dict[str, Any] = {"clock": lambda: 0.0, "now": lambda: NOW, "git": GitInfo(None, None)}
    run_one(spec, optimizer=build_optimizer(spec, space), evaluator=SmoothEvaluator(space),
            results_dir=tmp_path / "full", **kw)  # fmt: skip

    class Boom(SmoothEvaluator):
        calls = 0

        def evaluate(self, cfg: DesignConfig) -> EvalResult:
            Boom.calls += 1
            if Boom.calls == 10:  # setelah tahap init, di tengah tahap GP
                raise RuntimeError("putus")
            return super().evaluate(cfg)

    with pytest.raises(RuntimeError):
        run_one(spec, optimizer=build_optimizer(spec, space), evaluator=Boom(space),
                results_dir=tmp_path / "cut", **kw)  # fmt: skip
    run_one(spec, optimizer=build_optimizer(spec, space), evaluator=SmoothEvaluator(space),
            results_dir=tmp_path / "cut", resume=True, **kw)  # fmt: skip
    full, cut = run_dir_for(tmp_path / "full", spec), run_dir_for(tmp_path / "cut", spec)
    assert (cut / "evals.csv").read_bytes() == (full / "evals.csv").read_bytes()
    assert (cut / "meta.json").read_bytes() == (full / "meta.json").read_bytes()


def test_vanilla_run_with_fake_evaluator_completes(
    resnet: Workload, arch: ArchSpec, tmp_path: Path
) -> None:
    spec = _vanilla_spec(resnet, arch, budget=12)
    space = DesignSpace(resnet, arch)
    out = run_one(spec, optimizer=build_optimizer(spec, space), evaluator=FakeEvaluator(),
                  results_dir=tmp_path, git=GitInfo(None, None))  # fmt: skip
    assert out.status == "completed" and out.n_evals == 12
