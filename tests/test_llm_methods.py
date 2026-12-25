"""Tes M8: tiga metode LLM, sink llm_log, peralihan stage, repair, resume."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types

from cfbo.contracts import Workload
from cfbo.llm.client import (
    CachingClient,
    GeminiClient,
    ResponseCache,
    ScriptedClient,
    ScriptedSanityClient,
)
from cfbo.runner import GpSettings, LlmSettings, RunSpec, build_optimizer, run_dir_for, run_one
from cfbo.space import DesignSpace
from cfbo.store import RunStore
from tests.fakes import FakeEvaluator
from tests.llm_helpers import INVALID_JSON, VALID_JSON

LLM = LlmSettings(provider="scripted", model="scripted", temperature=0.7, thinking_level="MEDIUM")
GP = GpSettings(pool_size=50, ei_xi=0.01, penalty_lambda=1.5)
ANSWERS = [*INVALID_JSON[:3], *VALID_JSON[:5]]


def _spec(method: str, resnet: Workload, arch: Any, **over: Any) -> RunSpec:
    kw: dict[str, Any] = {
        "exp_id": "m8", "method": method, "workload": resnet, "arch": arch, "seed": 42,
        "budget": 8, "n_llm": 8 if method == "llm_only" else 4, "backend": "fake",
        "llm": LLM, "gp": None if method == "llm_only" else GP,
    }  # fmt: skip
    kw.update(over)
    return RunSpec(**kw)


def _go(spec: RunSpec, root: Path, client: Any, evaluator: Any = None, resume: bool = False):
    space = DesignSpace(spec.workload, spec.arch)
    run_one(
        spec,
        optimizer=build_optimizer(spec, space, client),
        evaluator=evaluator or FakeEvaluator(),
        results_dir=root,
        resume=resume,
        clock=lambda: 0.0,
        now=lambda: "2026-12-25T00:00:00Z",
    )
    return RunStore(run_dir_for(root, spec))


@pytest.mark.parametrize("method", ["llm_only", "llm_bo_nofb", "cf_llm_bo"])
def test_stage_switches_exactly_after_n_llm(method, resnet, arch, tmp_path) -> None:
    spec = _spec(method, resnet, arch)
    store = _go(spec, tmp_path, ScriptedClient(ANSWERS))
    stages = [r["stage"] for r in store.read_evals()]
    assert stages == ["llm"] * spec.n_llm + ["bo"] * (spec.budget - spec.n_llm)
    log = store.read_llm_log()
    assert [e["iter"] for e in log] == list(range(1, spec.n_llm + 1))
    assert {e["run_id"] for e in log} == {spec.run_id}


def test_nofb_and_cf_same_answers_differ_only_in_diagnosis(resnet, arch, tmp_path) -> None:
    out = {}
    for method in ("llm_bo_nofb", "cf_llm_bo"):
        store = _go(_spec(method, resnet, arch), tmp_path, ScriptedClient(ANSWERS))
        out[method] = (store.read_evals()[:4], store.read_llm_log())
    (rows_a, log_a), (rows_b, log_b) = out.values()
    assert [r["config_json"] for r in rows_a] == [r["config_json"] for r in rows_b]
    assert any("DIAGNOSIS" in e["prompt"] for e in log_b)
    for a, b in zip(log_a, log_b, strict=True):
        kept = [ln for ln in b["prompt"].splitlines() if not ln.lstrip().startswith("DIAGNOSIS")]
        assert a["prompt"].splitlines() == kept


def test_repair_flags_follow_previous_invalid(resnet, arch, tmp_path) -> None:
    rows = _go(_spec("llm_only", resnet, arch), tmp_path, ScriptedClient(ANSWERS)).read_evals()
    assert rows[0]["is_repair"] == "False"
    for prev, row in zip(rows, rows[1:], strict=False):
        expected = prev["valid"] == "False"
        assert (row["is_repair"] == "True") is expected
        assert row["parent_iter"] == (prev["iter"] if expected else "")


class _FailAt:
    def __init__(self, at: int) -> None:
        self.n, self.at, self.inner = 0, at, FakeEvaluator()
        self.name = self.inner.name

    def evaluate(self, cfg: Any) -> Any:
        self.n += 1
        if self.n == self.at:
            raise RuntimeError("putus")
        return self.inner.evaluate(cfg)


@pytest.mark.parametrize("at", [3, 6])
def test_resume_with_sanity_client_is_identical(at, resnet, arch, tmp_path) -> None:
    spec = _spec("cf_llm_bo", resnet, arch)
    space = DesignSpace(resnet, arch)
    full = _go(spec, tmp_path / "full", ScriptedSanityClient(space))
    with pytest.raises(RuntimeError, match="putus"):
        _go(spec, tmp_path / "cut", ScriptedSanityClient(space), evaluator=_FailAt(at))
    cut = _go(spec, tmp_path / "cut", ScriptedSanityClient(space), resume=True)
    assert cut.read_evals() == full.read_evals()


def test_llm_method_without_client_fails_hard(resnet, arch) -> None:
    with pytest.raises(ValueError, match="klien"):
        build_optimizer(_spec("cf_llm_bo", resnet, arch), DesignSpace(resnet, arch))


def test_every_logged_attempt_is_a_model_call_and_cache_is_per_run(resnet, arch, tmp_path) -> None:
    spec = _spec("llm_only", resnet, arch, budget=1, n_llm=1)
    run_dir = run_dir_for(tmp_path, spec)
    inner = ScriptedClient(["rusak"] * 4, model="m")
    store = _go(spec, tmp_path, CachingClient(inner, ResponseCache(run_dir / "llm_cache")))
    assert len(store.read_llm_log()) == 4
    assert len(inner.calls) == 4
    assert len(list((run_dir / "llm_cache").glob("*.json"))) == 4


def test_thinking_level_is_sent_to_gemini() -> None:
    sent = []

    def generate(**kw):
        sent.append(kw["config"])
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="x")]))]
        )

    sdk = SimpleNamespace(models=SimpleNamespace(generate_content=generate))
    GeminiClient("m", api_key="k", sdk_client=sdk, thinking_level="MEDIUM").complete("p", 0.7)
    assert sent[0].thinking_config.thinking_level == types.ThinkingLevel.MEDIUM


def test_meta_records_thinking_level(resnet, arch, tmp_path) -> None:
    llm_meta = _go(_spec("llm_only", resnet, arch), tmp_path, ScriptedClient(ANSWERS)).read_meta()
    assert llm_meta["thinking_level"] == "MEDIUM"
    rnd = _spec("random", resnet, arch, llm=None, gp=None, n_llm=None)
    assert _go(rnd, tmp_path, None).read_meta()["thinking_level"] is None


def test_thinking_level_changes_config_hash(resnet, arch) -> None:
    high = LLM.model_copy(update={"thinking_level": "HIGH"})
    a, b = _spec("cf_llm_bo", resnet, arch), _spec("cf_llm_bo", resnet, arch, llm=high)
    assert a.spec_hash() != b.spec_hash()
