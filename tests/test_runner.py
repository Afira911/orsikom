"""Tes runner.run_one (M5): anggaran persis, resume identik, aborted, penolakan resume."""

from __future__ import annotations

import itertools
import json
import re
from pathlib import Path
from typing import Any

import pytest

import cfbo
from cfbo.contracts import DesignConfig, EvalResult, Optimizer, Proposal, RunState, Workload
from cfbo.optimizers.base import METHOD_IDS
from cfbo.optimizers.random_search import RandomSearch
from cfbo.runner import (
    GitInfo,
    ResumeError,
    RunExistsError,
    RunSpec,
    build_optimizer,
    run_dir_for,
    run_one,
)
from cfbo.space import DesignSpace
from cfbo.store import RunStore, validate_evals_rows, validate_meta
from tests.fakes import FakeEvaluator
from tests.newline_helpers import assert_lf_only, windows_newlines  # noqa: F401

GIT = GitInfo(commit="deadbeef", dirty=False)
FIXED_NOW = "2026-12-19T00:00:00Z"


def _now() -> str:
    return FIXED_NOW


def _zero_clock() -> float:
    return 0.0


@pytest.fixture
def make_spec(resnet: Workload, arch: Any):
    def _make(**over: Any) -> RunSpec:
        kw: dict[str, Any] = {
            "exp_id": "exp1",
            "method": "random",
            "workload": resnet,
            "arch": arch,
            "seed": 42,
            "budget": 30,
            "backend": "fake",
        }
        kw.update(over)
        return RunSpec(**kw)

    return _make


def _go(
    spec: RunSpec,
    root: Path,
    *,
    evaluator: Any = None,
    optimizer: Optimizer | None = None,
    resume: bool = False,
    **kw: Any,
):
    space = DesignSpace(spec.workload, spec.arch)
    return run_one(
        spec,
        optimizer=optimizer if optimizer is not None else build_optimizer(spec, space),
        evaluator=evaluator if evaluator is not None else FakeEvaluator(),
        results_dir=root,
        resume=resume,
        clock=kw.pop("clock", _zero_clock),
        now=kw.pop("now", _now),
        git=kw.pop("git", GIT),
        **kw,
    )


class FailAtCall:
    """Evaluator yang melempar pada panggilan ke-n (1-based); selain itu = FakeEvaluator."""

    name = "fake"

    def __init__(self, n: int, exc: BaseException | None = None) -> None:
        self.n = n
        self.calls = 0
        self.exc = exc if exc is not None else RuntimeError("boom")
        self.inner = FakeEvaluator()

    def evaluate(self, cfg: DesignConfig) -> EvalResult:
        self.calls += 1
        if self.calls == self.n:
            raise self.exc
        return self.inner.evaluate(cfg)


class CountingEvaluator(FakeEvaluator):
    def __init__(self) -> None:
        self.calls = 0

    def evaluate(self, cfg: DesignConfig) -> EvalResult:
        self.calls += 1
        return super().evaluate(cfg)


def _read(run_dir: Path, name: str) -> bytes:
    return (run_dir / name).read_bytes()


# --------------------------------------------------------------------- spec dan lokasi
def test_run_id_and_dir(make_spec, tmp_path: Path) -> None:
    spec = make_spec()
    assert spec.run_id == "exp1/resnet50_conv3x/random/seed_42"
    assert run_dir_for(tmp_path, spec) == tmp_path / "exp1/resnet50_conv3x/random/seed_42"


def test_spec_hash_stable_and_sensitive(make_spec, bert: Workload, arch: Any) -> None:
    base = make_spec()
    assert base.spec_hash() == make_spec().spec_hash()
    assert re.fullmatch(r"[0-9a-f]{64}", base.spec_hash())
    others = [
        make_spec(seed=43),
        make_spec(budget=31),
        make_spec(workload=bert),
        make_spec(backend="analytical_v2"),
        make_spec(exp_id="exp2"),
        make_spec(arch=arch.model_copy(update={"pe_max": 512})),
    ]
    hashes = {base.spec_hash(), *(o.spec_hash() for o in others)}
    assert len(hashes) == len(others) + 1


def test_build_optimizer_random_and_unimplemented(make_spec, resnet: Workload, arch: Any) -> None:
    space = DesignSpace(resnet, arch)
    assert isinstance(build_optimizer(make_spec(), space), RandomSearch)
    for method in ("llm_only", "llm_bo_nofb", "cf_llm_bo"):
        with pytest.raises(NotImplementedError, match=method):
            build_optimizer(make_spec(method=method), space)


# ------------------------------------------------------------------------ run normal
def test_budget_exact_no_duplicates_all_rows_valid(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=60)
    outcome = _go(spec, tmp_path)
    assert outcome.status == "completed" and outcome.n_evals == 60
    st = RunStore(run_dir_for(tmp_path, spec))
    rows = st.read_evals()
    assert len(rows) == 60
    assert [int(r["iter"]) for r in rows] == list(range(1, 61))  # iter mulai 1
    assert len({r["config_json"] for r in rows}) == 60
    validate_evals_rows(rows)  # setiap baris lolos validator skema
    assert {r["stage"] for r in rows} == {"random"}
    assert {r["candidate_source"] for r in rows} == {"random"}
    assert any(r["valid"] == "True" for r in rows) and any(r["valid"] == "False" for r in rows)
    # valid maupun invalid memakai 1 anggaran
    assert {r["valid"] for r in rows} == {"True", "False"}


def test_run_dir_has_exactly_three_files(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=5)
    _go(spec, tmp_path)
    names = sorted(p.name for p in run_dir_for(tmp_path, spec).iterdir())
    assert names == ["evals.csv", "llm_log.jsonl", "meta.json"]


def test_meta_completed_contents(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=12)
    _go(spec, tmp_path)
    meta = RunStore(run_dir_for(tmp_path, spec)).read_meta()
    validate_meta(meta)
    assert meta["brief_version"] == cfbo.BRIEF_VERSION
    assert meta["status"] == "completed" and meta["abort_reason"] is None
    assert meta["n_evals_done"] == 12 and meta["budget"] == 12
    assert meta["run_id"] == spec.run_id and meta["exp_id"] == "exp1"
    assert (meta["method"], meta["workload"], meta["seed"]) == ("random", "resnet50_conv3x", 42)
    assert meta["backend"] == "fake"
    assert meta["config_hash"] == spec.spec_hash()
    assert meta["git_commit"] == "deadbeef" and meta["git_dirty"] is False
    assert meta["started_utc"] == FIXED_NOW and meta["finished_utc"] == FIXED_NOW
    assert meta["fallback_count"] == 0 and meta["convergence_warnings"] == 0
    for key in ("llm_model", "temperature", "pool_size", "penalty_lambda", "ei_xi", "n_llm"):
        assert meta[key] is None  # tak relevan untuk metode random
    libs = meta["library_versions"]
    assert {"python", "numpy", "scipy", "scikit-learn", "pandas", "pydantic"} <= set(libs)
    assert isinstance(libs["numpy"], str)


def test_meta_records_llm_and_gp_settings_when_given(make_spec, tmp_path: Path) -> None:
    from cfbo.runner import GpSettings, LlmSettings

    spec = make_spec(
        budget=4,
        n_llm=2,
        llm=LlmSettings(provider="scripted", model="m", temperature=0.7),
        gp=GpSettings(pool_size=2000, ei_xi=0.01, penalty_lambda=1.5),
    )
    _go(spec, tmp_path)
    meta = RunStore(run_dir_for(tmp_path, spec)).read_meta()
    assert meta["n_llm"] == 2 and meta["llm_model"] == "m" and meta["temperature"] == 0.7
    assert (meta["pool_size"], meta["ei_xi"], meta["penalty_lambda"]) == (2000, 0.01, 1.5)


def test_deterministic_across_independent_runs(make_spec, tmp_path: Path) -> None:
    spec = make_spec()
    _go(spec, tmp_path / "a")
    _go(spec, tmp_path / "b")
    for name in ("evals.csv", "meta.json", "llm_log.jsonl"):
        assert _read(run_dir_for(tmp_path / "a", spec), name) == _read(
            run_dir_for(tmp_path / "b", spec), name
        )


def test_different_seeds_give_different_sequences(make_spec, tmp_path: Path) -> None:
    a, b = make_spec(seed=42), make_spec(seed=123)
    _go(a, tmp_path)
    _go(b, tmp_path)
    ra = RunStore(run_dir_for(tmp_path, a)).read_evals()
    rb = RunStore(run_dir_for(tmp_path, b)).read_evals()
    assert [r["config_json"] for r in ra] != [r["config_json"] for r in rb]


def test_wall_time_uses_injected_clock_twice_per_iteration(make_spec, tmp_path: Path) -> None:
    counter = itertools.count()
    spec = make_spec(budget=4)
    _go(spec, tmp_path, clock=lambda: next(counter) * 0.5)
    rows = RunStore(run_dir_for(tmp_path, spec)).read_evals()
    assert [r["wall_time_s"] for r in rows] == ["0.5"] * 4


def test_default_clock_and_now_work(make_spec, resnet: Workload, arch: Any, tmp_path: Path) -> None:
    spec = make_spec(budget=3)
    space = DesignSpace(resnet, arch)
    run_one(
        spec, optimizer=build_optimizer(spec, space), evaluator=FakeEvaluator(),
        results_dir=tmp_path, git=GIT,
    )  # fmt: skip
    st = RunStore(run_dir_for(tmp_path, spec))
    assert all(float(r["wall_time_s"]) >= 0 for r in st.read_evals())
    meta = st.read_meta()
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", meta["started_utc"])


def test_optimizer_sees_consecutive_iterations(make_spec, resnet: Workload, arch: Any, tmp_path):
    seen: list[tuple[int, int]] = []

    class Recorder:
        def __init__(self, inner: RandomSearch) -> None:
            self.inner = inner

        def propose(self, state: RunState, it: int) -> Proposal:
            seen.append((it, len(state.history)))
            return self.inner.propose(state, it)

    spec = make_spec(budget=8)
    space = DesignSpace(resnet, arch)
    _go(spec, tmp_path, optimizer=Recorder(RandomSearch(space, 42)))
    assert seen == [(i, i - 1) for i in range(1, 9)]


def test_fallback_count_comes_from_rows(make_spec, resnet: Workload, arch: Any, tmp_path: Path):
    class Fallbacky:
        def __init__(self, inner: RandomSearch) -> None:
            self.inner = inner

        def propose(self, state: RunState, it: int) -> Proposal:
            p = self.inner.propose(state, it)
            if it % 3 == 0:
                return p.model_copy(update={"stage": "llm", "candidate_source": "fallback_random"})
            return p

    spec = make_spec(budget=10)
    space = DesignSpace(resnet, arch)
    _go(spec, tmp_path, optimizer=Fallbacky(RandomSearch(space, 42)))
    assert RunStore(run_dir_for(tmp_path, spec)).read_meta()["fallback_count"] == 3


def test_convergence_warnings_hook_accumulates_over_resume(
    make_spec, resnet: Workload, arch: Any, tmp_path: Path
) -> None:
    class Warny:
        convergence_warnings = 0

        def __init__(self, inner: RandomSearch) -> None:
            self.inner = inner

        def propose(self, state: RunState, it: int) -> Proposal:
            self.convergence_warnings += 1
            return self.inner.propose(state, it)

    spec = make_spec(budget=10)
    space = DesignSpace(resnet, arch)
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path, optimizer=Warny(RandomSearch(space, 42)), evaluator=FailAtCall(6))
    st = RunStore(run_dir_for(tmp_path, spec))
    assert st.read_meta()["convergence_warnings"] == 5  # hanya iterasi 1-5 yang tertulis
    _go(spec, tmp_path, optimizer=Warny(RandomSearch(space, 42)), resume=True)
    # Sama dengan run tanpa henti (10 iterasi): iterasi 6 yang gagal tidak terhitung dua kali.
    assert st.read_meta()["convergence_warnings"] == 10


# ------------------------------------------------------------------------------ aborted
def test_evaluator_exception_marks_aborted_and_propagates(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=10)
    with pytest.raises(RuntimeError, match="boom"):
        _go(spec, tmp_path, evaluator=FailAtCall(4))
    st = RunStore(run_dir_for(tmp_path, spec))
    meta = st.read_meta()
    validate_meta(meta)
    assert meta["status"] == "aborted"
    assert meta["abort_reason"] == "RuntimeError: boom"
    assert meta["n_evals_done"] == 3 and meta["finished_utc"] == FIXED_NOW
    rows = st.read_evals()
    assert len(rows) == 3  # baris yang gagal tidak ditulis
    validate_evals_rows(rows)


def test_exception_on_first_iteration(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=5)
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path, evaluator=FailAtCall(1))
    st = RunStore(run_dir_for(tmp_path, spec))
    assert st.read_meta()["status"] == "aborted" and st.read_evals() == []


def test_keyboard_interrupt_also_marks_aborted(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=6)
    with pytest.raises(KeyboardInterrupt):
        _go(spec, tmp_path, evaluator=FailAtCall(3, KeyboardInterrupt()))
    meta = RunStore(run_dir_for(tmp_path, spec)).read_meta()
    assert meta["status"] == "aborted" and meta["abort_reason"].startswith("KeyboardInterrupt")


def test_duplicate_proposal_aborts_instead_of_being_swallowed(
    make_spec, resnet: Workload, arch: Any, tmp_path: Path
) -> None:
    class Dup:
        def __init__(self, inner: RandomSearch) -> None:
            self.inner = inner
            self.first: Proposal | None = None

        def propose(self, state: RunState, it: int) -> Proposal:
            if self.first is None:
                self.first = self.inner.propose(state, it)
            return self.first

    spec = make_spec(budget=5)
    space = DesignSpace(resnet, arch)
    with pytest.raises(ValueError, match="duplikat"):
        _go(spec, tmp_path, optimizer=Dup(RandomSearch(space, 42)))
    st = RunStore(run_dir_for(tmp_path, spec))
    assert len(st.read_evals()) == 1
    meta = st.read_meta()
    assert meta["status"] == "aborted" and "duplikat" in meta["abort_reason"]


def test_proposal_rejected_by_schema_aborts(
    make_spec, resnet: Workload, arch: Any, tmp_path: Path
) -> None:
    class BadParent:
        def __init__(self, inner: RandomSearch) -> None:
            self.inner = inner

        def propose(self, state: RunState, it: int) -> Proposal:
            p = self.inner.propose(state, it)
            return p.model_copy(update={"is_repair": True, "parent_iter": it})  # harus < iter

    spec = make_spec(budget=3)
    space = DesignSpace(resnet, arch)
    with pytest.raises(Exception, match="parent_iter"):
        _go(spec, tmp_path, optimizer=BadParent(RandomSearch(space, 42)))
    st = RunStore(run_dir_for(tmp_path, spec))
    assert st.read_evals() == [] and st.read_meta()["status"] == "aborted"


# ------------------------------------------------------------------------------- resume
@pytest.mark.parametrize("k", [1, 2, 13, 29])
def test_resume_after_exception_is_byte_identical(make_spec, tmp_path: Path, k: int) -> None:
    spec = make_spec(budget=30)
    _go(spec, tmp_path / "full")
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path / "cut", evaluator=FailAtCall(k + 1))
    cut = run_dir_for(tmp_path / "cut", spec)
    assert len(RunStore(cut).read_evals()) == k
    outcome = _go(spec, tmp_path / "cut", resume=True)
    assert outcome.status == "completed" and outcome.n_evals == 30
    assert outcome.resumed_from == k
    full = run_dir_for(tmp_path / "full", spec)
    for name in ("evals.csv", "meta.json", "llm_log.jsonl"):
        assert _read(cut, name) == _read(full, name), name


@pytest.mark.parametrize("meta_lag", [0, 1])
def test_resume_after_hard_kill_is_byte_identical(make_spec, tmp_path: Path, meta_lag: int) -> None:
    """Proses mati tanpa menulis `aborted`: status tetap running; meta boleh tertinggal 1 baris."""
    spec = make_spec(budget=30)
    _go(spec, tmp_path / "full")
    full = run_dir_for(tmp_path / "full", spec)
    _go(spec, tmp_path / "cut")
    cut = run_dir_for(tmp_path / "cut", spec)
    k = 17
    lines = _read(cut, "evals.csv").decode().splitlines(keepends=True)
    (cut / "evals.csv").write_bytes("".join(lines[: k + 1]).encode("utf-8"))  # header + k baris
    st = RunStore(cut)
    meta = st.read_meta()
    meta.update(status="running", finished_utc=None, n_evals_done=k - meta_lag)
    st.write_meta(meta)
    outcome = _go(spec, tmp_path / "cut", resume=True)
    assert outcome.resumed_from == k
    for name in ("evals.csv", "meta.json"):
        assert _read(cut, name) == _read(full, name), name


def test_resume_does_not_reevaluate_done_iterations(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=20)
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path, evaluator=FailAtCall(9))
    counting = CountingEvaluator()
    _go(spec, tmp_path, evaluator=counting, resume=True)
    assert counting.calls == 20 - 8


def test_resume_completed_run_is_noop(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=10)
    _go(spec, tmp_path)
    run_dir = run_dir_for(tmp_path, spec)
    before = {n: _read(run_dir, n) for n in ("evals.csv", "meta.json", "llm_log.jsonl")}
    counting = CountingEvaluator()
    outcome = _go(spec, tmp_path, evaluator=counting, resume=True)
    assert counting.calls == 0
    assert outcome.status == "completed" and outcome.n_evals == 10
    assert outcome.resumed_from == 10
    assert {n: _read(run_dir, n) for n in before} == before


def test_resume_on_missing_run_starts_fresh(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=6)
    outcome = _go(spec, tmp_path, resume=True)
    assert outcome.status == "completed" and outcome.resumed_from == 0


def test_existing_run_without_resume_is_refused_and_untouched(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=6)
    _go(spec, tmp_path)
    run_dir = run_dir_for(tmp_path, spec)
    before = {n: _read(run_dir, n) for n in ("evals.csv", "meta.json", "llm_log.jsonl")}
    counting = CountingEvaluator()
    with pytest.raises(RunExistsError):
        _go(spec, tmp_path, evaluator=counting)
    assert counting.calls == 0
    assert {n: _read(run_dir, n) for n in before} == before


@pytest.mark.parametrize(
    "change",
    [{"budget": 31}, {"backend": "analytical_v2"}, {"n_llm": 3}],
)
def test_resume_refused_when_spec_hash_differs(
    make_spec, tmp_path: Path, change: dict[str, Any]
) -> None:
    spec = make_spec(budget=30)
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path, evaluator=FailAtCall(8))
    run_dir = run_dir_for(tmp_path, spec)
    before = {n: _read(run_dir, n) for n in ("evals.csv", "meta.json")}
    other = make_spec(**{"budget": 30, **change})
    counting = CountingEvaluator()
    with pytest.raises(ResumeError, match="hash"):
        _go(other, tmp_path, evaluator=counting, resume=True)
    assert counting.calls == 0
    assert {n: _read(run_dir, n) for n in before} == before  # tidak ada yang berubah


def test_resume_refused_when_evals_missing_meta(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=5)
    _go(spec, tmp_path)
    (run_dir_for(tmp_path, spec) / "meta.json").unlink()
    with pytest.raises(ResumeError, match="meta"):
        _go(spec, tmp_path, resume=True)


def test_resume_refused_when_csv_has_more_rows_than_budget(make_spec, tmp_path: Path) -> None:
    big = make_spec(budget=10)
    _go(big, tmp_path)
    run_dir = run_dir_for(tmp_path, big)
    meta = json.loads((run_dir / "meta.json").read_text())
    meta.update(budget=5, status="running", finished_utc=None, n_evals_done=5)
    small = make_spec(budget=5)
    meta["config_hash"] = small.spec_hash()
    (run_dir / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ResumeError, match="budget"):
        _go(small, tmp_path, resume=True)


def test_resume_refused_when_meta_ahead_of_csv(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=10)
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path, evaluator=FailAtCall(5))
    st = RunStore(run_dir_for(tmp_path, spec))
    meta = st.read_meta()
    meta["n_evals_done"] = 9
    st.write_meta(meta)
    with pytest.raises(ResumeError, match="n_evals_done"):
        _go(spec, tmp_path, resume=True)


def test_resume_refused_when_csv_rows_have_gap(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=10)
    _go(spec, tmp_path)
    run_dir = run_dir_for(tmp_path, spec)
    lines = (run_dir / "evals.csv").read_text().splitlines(keepends=True)
    del lines[3]  # hapus iter 3
    (run_dir / "evals.csv").write_text("".join(lines))
    st = RunStore(run_dir)
    meta = st.read_meta()
    meta.update(status="running", finished_utc=None, n_evals_done=2)
    st.write_meta(meta)
    with pytest.raises(Exception, match="iter"):
        _go(spec, tmp_path, resume=True)


def test_resume_replay_consistency_with_optimizer(make_spec, tmp_path: Path) -> None:
    """Dua resume bertingkat (abort lalu abort lagi) tetap identik dengan run penuh."""
    spec = make_spec(budget=30)
    _go(spec, tmp_path / "full")
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path / "cut", evaluator=FailAtCall(6))
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path / "cut", evaluator=FailAtCall(10), resume=True)
    _go(spec, tmp_path / "cut", resume=True)
    cut, full = run_dir_for(tmp_path / "cut", spec), run_dir_for(tmp_path / "full", spec)
    for name in ("evals.csv", "meta.json"):
        assert _read(cut, name) == _read(full, name)


def test_budget_zero_rejected(make_spec) -> None:
    with pytest.raises(ValueError):
        make_spec(budget=0)


def test_hash_of_workload_is_part_of_spec(make_spec, resnet: Workload) -> None:
    changed = resnet.model_copy(update={"K": resnet.K * 2})
    assert make_spec().spec_hash() != make_spec(workload=changed).spec_hash()


def test_method_must_be_known(make_spec) -> None:
    with pytest.raises(ValueError):
        make_spec(method="annealing")
    assert set(METHOD_IDS) >= {"random"}


def test_method_literal_matches_method_ids() -> None:
    import typing

    from cfbo.runner import MethodName

    assert list(typing.get_args(MethodName)) == list(METHOD_IDS)


@pytest.mark.usefixtures("windows_newlines")
def test_result_files_use_lf_line_endings_even_on_windows(make_spec, tmp_path: Path) -> None:
    """evals.csv, meta.json, llm_log.jsonl harus LF murni: hasil identik antar sistem operasi."""
    spec = make_spec(budget=4)
    _go(spec, tmp_path)
    d = run_dir_for(tmp_path, spec)
    assert_lf_only(d / "evals.csv", d / "meta.json", d / "llm_log.jsonl")


@pytest.mark.usefixtures("windows_newlines")
def test_meta_rewrite_and_abort_keep_lf_line_endings(make_spec, tmp_path: Path) -> None:
    spec = make_spec(budget=6)
    with pytest.raises(RuntimeError):
        _go(spec, tmp_path, evaluator=FailAtCall(3))  # jalur "aborted" menulis ulang meta.json
    d = run_dir_for(tmp_path, spec)
    assert_lf_only(d / "meta.json", d / "evals.csv")
    _go(spec, tmp_path, resume=True)  # jalur resume menulis ulang meta.json beberapa kali
    assert_lf_only(d / "meta.json", d / "evals.csv")
