"""Tes optimizers/base.py dan random_search.py (M5)."""

from __future__ import annotations

import numpy as np
import pytest

from cfbo.constraints import ConstraintChecker
from cfbo.contracts import Optimizer, RunState
from cfbo.optimizers.base import METHOD_IDS, iteration_rng
from cfbo.optimizers.random_search import RandomSearch
from cfbo.space import DesignSpace
from tests.fakes import FakeEvaluator


@pytest.fixture
def space(resnet, arch) -> DesignSpace:
    return DesignSpace(resnet, arch)


def test_method_ids_follow_brief_table_order() -> None:
    assert METHOD_IDS == {
        "random": 0,
        "vanilla_gp_bo": 1,
        "llm_only": 2,
        "llm_bo_nofb": 3,
        "cf_llm_bo": 4,
    }


def test_iteration_rng_is_seedsequence_of_seed_method_iter() -> None:
    got = iteration_rng(42, 3, 7).integers(0, 2**62, size=8)
    expected = np.random.default_rng(np.random.SeedSequence([42, 3, 7])).integers(0, 2**62, size=8)
    assert np.array_equal(got, expected)


def test_iteration_rng_differs_across_seed_method_iter() -> None:
    draws = {
        tuple(iteration_rng(s, m, i).integers(0, 2**62, size=4))
        for s in (1, 2)
        for m in (0, 1)
        for i in (1, 2)
    }
    assert len(draws) == 8


def test_random_search_satisfies_optimizer_protocol(space: DesignSpace) -> None:
    assert isinstance(RandomSearch(space, seed=1), Optimizer)


def test_proposal_fields(space: DesignSpace) -> None:
    p = RandomSearch(space, seed=1).propose(RunState(), 1)
    assert p.stage == "random" and p.candidate_source == "random"
    assert p.is_repair is False and p.parent_iter is None
    assert p.surrogate_trained is False
    assert p.predicted_log_edp is None and p.predicted_p_valid is None
    assert p.llm_meta is None


def test_propose_is_deterministic_per_seed_and_iteration(space: DesignSpace) -> None:
    a = RandomSearch(space, seed=42).propose(RunState(), 5)
    b = RandomSearch(space, seed=42).propose(RunState(), 5)
    assert a == b
    assert RandomSearch(space, seed=43).propose(RunState(), 5) != a
    assert RandomSearch(space, seed=42).propose(RunState(), 6) != a


def test_propose_does_not_depend_on_call_order(space: DesignSpace) -> None:
    """Resume deterministik: proposal iterasi t hanya fungsi (seed, method_idx, t, riwayat)."""
    opt = RandomSearch(space, seed=42)
    first = opt.propose(RunState(), 9)
    opt.propose(RunState(), 1)
    opt.propose(RunState(), 2)
    assert opt.propose(RunState(), 9) == first


def test_method_idx_changes_stream(space: DesignSpace) -> None:
    a = RandomSearch(space, seed=42, method_idx=0).propose(RunState(), 1)
    b = RandomSearch(space, seed=42, method_idx=1).propose(RunState(), 1)
    assert a.cfg != b.cfg


def test_never_proposes_tried_config(space: DesignSpace) -> None:
    opt = RandomSearch(space, seed=7)
    ev = FakeEvaluator()
    state = RunState()
    for it in range(1, 201):
        p = opt.propose(state, it)
        assert p.cfg.config_hash() not in state.tried_hashes
        state.add(p, ev.evaluate(p.cfg))
    assert len(state.tried_hashes) == 200


def test_skips_excluded_even_if_rng_would_pick_it(space: DesignSpace) -> None:
    opt = RandomSearch(space, seed=3)
    first = opt.propose(RunState(), 1)
    state = RunState()
    state.add(first, FakeEvaluator().evaluate(first.cfg))
    again = opt.propose(state, 1)  # iterasi sama, tetapi config pertama sudah dicoba
    assert again.cfg != first.cfg


def test_proposals_are_in_space_and_never_factor_violations(
    space: DesignSpace, resnet, arch
) -> None:
    checker = ConstraintChecker(resnet, arch)
    opt = RandomSearch(space, seed=11)
    state = RunState()
    ev = FakeEvaluator()
    for it in range(1, 301):
        p = opt.propose(state, it)
        assert space.contains(p.cfg)
        assert all(d.code != "FACTOR_DIVISIBILITY_ERROR" for d in checker.check(p.cfg))
        state.add(p, ev.evaluate(p.cfg))


def test_stage_is_configurable_and_defaults_to_random(space: DesignSpace) -> None:
    assert RandomSearch(space, seed=1).propose(RunState(), 1).stage == "random"
    for stage in ("init", "bo", "llm"):
        p = RandomSearch(space, seed=1, stage=stage).propose(RunState(), 1)
        assert p.stage == stage and p.candidate_source == "random"


def test_stage_does_not_change_the_sampled_config(space: DesignSpace) -> None:
    a = RandomSearch(space, seed=9).propose(RunState(), 3)
    b = RandomSearch(space, seed=9, stage="init").propose(RunState(), 3)
    assert a.cfg == b.cfg
