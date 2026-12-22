"""Tes llm/agent.py (M7): LLMProposer dengan retry, fallback, kegagalan API, dan log."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors

from cfbo.contracts import ArchSpec, LLMResponse, Optimizer, RunState, Workload
from cfbo.llm.agent import LLMProposer
from cfbo.llm.client import (
    CachingClient,
    GeminiClient,
    LLMAPIError,
    ResponseCache,
    ScriptedClient,
)
from cfbo.llm.parse import parse_response
from cfbo.optimizers.base import METHOD_IDS
from cfbo.space import DesignSpace
from cfbo.store import RunStore, validate_llm_log_entry
from tests.llm_helpers import (
    FACTORS_JSON,
    INVALID_JSON,
    VALID_JSON,
    build_state,
    checker_for,
)
from tests.test_llm_client import SECRET, FakeSdk, _response

RUN_ID = "exp1/resnet50_conv3x/cf_llm_bo/seed_42"
NOW = "2026-12-19T00:00:00Z"
METHOD = METHOD_IDS["cf_llm_bo"]
GARBAGE = "I would pick a big tile."
OUT_OF_DOMAIN = json.dumps({**json.loads(VALID_JSON[0]), "loop_order": "XYZ"})


@pytest.fixture
def space(resnet: Workload, arch: ArchSpec) -> DesignSpace:
    return DesignSpace(resnet, arch)


@pytest.fixture
def checker(resnet: Workload, arch: ArchSpec):
    return checker_for(resnet, arch)


class Harness:
    def __init__(self, space: DesignSpace, client: Any, **kw: Any) -> None:
        self.log: list[dict[str, Any]] = []
        self.sleeps: list[float] = []
        opts: dict[str, Any] = {
            "run_id": RUN_ID, "seed": 42, "method_idx": METHOD, "temperature": 0.7,
            "with_diagnosis": True, "sleep": self.sleeps.append, "now": lambda: NOW,
            "log": self.log.append,
        }  # fmt: skip
        opts.update(kw)
        self.client = client
        self.proposer = LLMProposer(space, client, **opts)

    def propose(self, state: RunState, it: int | None = None):
        return self.proposer.propose(state, it if it is not None else len(state.history) + 1)


def _repair_state(checker) -> RunState:
    return build_state(checker, [(VALID_JSON[1], 3.0e6), (INVALID_JSON[1], 0.0)])


def _explore_state(checker) -> RunState:
    return build_state(checker, [(INVALID_JSON[0], 0.0), (VALID_JSON[1], 3.0e6)])


# --------------------------------------------------------------------------- jalur normal
def test_satisfies_optimizer_protocol(space: DesignSpace) -> None:
    assert isinstance(Harness(space, ScriptedClient([])).proposer, Optimizer)


def test_first_iteration_is_explore_and_logs_one_attempt(space: DesignSpace) -> None:
    h = Harness(space, ScriptedClient([VALID_JSON[0]], model="scripted-m"))
    p = h.propose(RunState())
    assert p.cfg.to_json() == VALID_JSON[0]
    assert (p.stage, p.candidate_source) == ("llm", "llm")
    assert p.is_repair is False and p.parent_iter is None
    assert p.surrogate_trained is False
    assert p.predicted_log_edp is None and p.predicted_p_valid is None
    sent_prompt, temp = h.client.calls[0]
    assert temp == 0.7
    (e,) = h.log
    validate_llm_log_entry(e)
    assert (e["run_id"], e["iter"], e["attempt"], e["mode"]) == (RUN_ID, 1, 1, "EXPLORE")
    assert e["prompt"] == sent_prompt
    assert e["prompt_sha256"] == hashlib.sha256(sent_prompt.encode("utf-8")).hexdigest()
    assert e["response_raw"] == VALID_JSON[0] and e["parse_status"] == "ok"
    assert e["parsed_config"] == json.loads(VALID_JSON[0])
    assert (e["model"], e["temperature"], e["timestamp_utc"]) == ("scripted-m", 0.7, NOW)
    assert p.llm_meta == {
        "llm_model": "scripted-m",
        "prompt_tokens": e["prompt_tokens"],
        "completion_tokens": e["completion_tokens"],
        "llm_retries": 0,
    }


def test_mode_is_explore_after_valid_and_repair_after_invalid(space: DesignSpace, checker) -> None:
    h = Harness(space, ScriptedClient([VALID_JSON[0], VALID_JSON[2]]))
    explore = h.propose(_explore_state(checker))
    assert explore.is_repair is False and explore.parent_iter is None
    assert h.log[-1]["mode"] == "EXPLORE"
    state = _repair_state(checker)
    repair = h.propose(state)
    assert repair.is_repair is True and repair.parent_iter == len(state.history)
    assert h.log[-1]["mode"] == "REPAIR" and h.log[-1]["iter"] == len(state.history) + 1
    assert "previous proposal" in h.client.calls[1][0]


def test_factor_violating_answer_is_accepted_as_an_llm_proposal(space: DesignSpace) -> None:
    p = Harness(space, ScriptedClient([FACTORS_JSON])).propose(RunState())
    assert p.candidate_source == "llm" and p.cfg.to_json() == FACTORS_JSON


def test_proposer_does_not_mutate_state(space: DesignSpace, checker) -> None:
    state = _repair_state(checker)
    before = (len(state.history), set(state.tried_hashes))
    Harness(space, ScriptedClient([VALID_JSON[0]])).propose(state)
    assert (len(state.history), set(state.tried_hashes)) == before


def test_iteration_must_follow_the_history(space: DesignSpace, checker) -> None:
    h = Harness(space, ScriptedClient([VALID_JSON[0]]))
    with pytest.raises(ValueError, match="iterasi"):
        h.proposer.propose(RunState(), 5)
    with pytest.raises(ValueError, match="iterasi"):
        h.proposer.propose(_repair_state(checker), 2)


def test_temperature_is_passed_to_the_client(space: DesignSpace) -> None:
    h = Harness(space, ScriptedClient([VALID_JSON[0]]), temperature=0.3)
    h.propose(RunState())
    assert h.client.calls[0][1] == 0.3 and h.log[0]["temperature"] == 0.3


def test_deterministic_across_fresh_instances(space: DesignSpace, checker) -> None:
    state = _repair_state(checker)
    a = Harness(space, ScriptedClient([VALID_JSON[0]])).propose(state)
    b = Harness(space, ScriptedClient([VALID_JSON[0]])).propose(state)
    assert a == b


# --------------------------------------------------------- nofb vs cf: hanya prompt berbeda
def test_with_and_without_diagnosis_differ_only_in_diagnosis_lines(
    space: DesignSpace, checker
) -> None:
    state = _repair_state(checker)
    cf = Harness(space, ScriptedClient([VALID_JSON[0]]), with_diagnosis=True)
    nofb = Harness(space, ScriptedClient([VALID_JSON[0]]), with_diagnosis=False)
    p_cf, p_nofb = cf.propose(state), nofb.propose(state)
    assert p_cf.cfg == p_nofb.cfg  # jawaban sama -> proposal sama
    prompt_cf, prompt_nofb = cf.client.calls[0][0], nofb.client.calls[0][0]
    kept = [ln for ln in prompt_cf.split("\n") if not ln.lstrip().startswith("DIAGNOSIS")]
    assert "\n".join(kept) == prompt_nofb != prompt_cf


# ----------------------------------------------------------------------------- retry parse
def test_json_error_then_ok_retries_once_with_feedback(space: DesignSpace) -> None:
    h = Harness(space, ScriptedClient([GARBAGE, VALID_JSON[0]]))
    p = h.propose(RunState())
    assert p.candidate_source == "llm" and p.llm_meta["llm_retries"] == 1  # type: ignore[index]
    first, second = h.client.calls[0][0], h.client.calls[1][0]
    assert second.startswith(first) and "## Correction needed" in second
    assert "not valid JSON" in second.split("## Correction needed")[1]
    assert [(e["attempt"], e["parse_status"]) for e in h.log] == [(1, "json_error"), (2, "ok")]
    assert h.log[0]["parsed_config"] is None and h.log[0]["response_raw"] == GARBAGE
    assert p.llm_meta["prompt_tokens"] == sum(e["prompt_tokens"] for e in h.log)  # type: ignore[index]
    assert p.llm_meta["completion_tokens"] == sum(e["completion_tokens"] for e in h.log)  # type: ignore[index]


def test_out_of_domain_and_duplicate_each_get_their_own_feedback(
    space: DesignSpace, checker
) -> None:
    state = build_state(checker, [(VALID_JSON[0], 4.0e6)])
    h = Harness(space, ScriptedClient([OUT_OF_DOMAIN, VALID_JSON[0], VALID_JSON[2]]))
    p = h.propose(state)
    assert p.cfg.to_json() == VALID_JSON[2] and p.llm_meta["llm_retries"] == 2  # type: ignore[index]
    assert [e["parse_status"] for e in h.log] == ["out_of_domain", "duplicate", "ok"]
    p2, p3 = h.client.calls[1][0], h.client.calls[2][0]
    fix2 = p2.split("## Correction needed")[1]
    fix3 = p3.split("## Correction needed")[1]
    assert "loop_order" in fix2 and "already evaluated" in fix3
    assert "loop_order" not in fix3  # hanya umpan balik terbaru, tidak menumpuk
    assert h.log[0]["parsed_config"]["loop_order"] == "XYZ"  # type: ignore[index]


def test_exhausted_parse_retries_fall_back_to_random(space: DesignSpace, checker) -> None:
    state = _repair_state(checker)
    answers = [GARBAGE, OUT_OF_DOMAIN, json.dumps({"tm1": 1}), VALID_JSON[1]]  # 4: duplikat
    h = Harness(space, ScriptedClient(answers))
    p = h.propose(state)
    assert len(h.client.calls) == 4  # 1 percobaan awal + 3 retry; tidak ada panggilan ke-5
    assert (p.stage, p.candidate_source) == ("llm", "fallback_random")
    assert p.is_repair is False and p.parent_iter is None  # bukan upaya perbaikan LLM
    assert p.cfg.config_hash() not in state.tried_hashes
    assert p.llm_meta["llm_retries"] == 3  # type: ignore[index]
    assert [e["attempt"] for e in h.log] == [1, 2, 3, 4]
    assert [e["parse_status"] for e in h.log] == [
        "json_error", "out_of_domain", "json_error", "duplicate",
    ]  # fmt: skip
    assert all(e["mode"] == "REPAIR" for e in h.log)


def test_fallback_is_deterministic_and_varies_with_seed_and_iteration(
    space: DesignSpace, checker
) -> None:
    state = _repair_state(checker)

    def fallback(seed: int = 42, it: int | None = None):
        h = Harness(space, ScriptedClient([GARBAGE] * 4), seed=seed)
        return h.propose(state, it).cfg

    assert fallback() == fallback()
    assert fallback(seed=43) != fallback()
    assert fallback(it=len(state.history) + 1) == fallback()


def test_fallback_uses_a_different_random_stream_each_iteration(
    space: DesignSpace, checker
) -> None:
    """RNG per iterasi: dua iterasi berbeda tidak boleh menarik sampel acak yang sama."""
    short = build_state(checker, [(VALID_JSON[1], 3.0e6), (INVALID_JSON[1], 0.0)])
    longer = build_state(
        checker, [(VALID_JSON[1], 3.0e6), (INVALID_JSON[1], 0.0), (VALID_JSON[2], 4.0e6),
                  (INVALID_JSON[2], 0.0)]
    )  # fmt: skip

    def fallback(state: RunState):
        return Harness(space, ScriptedClient([GARBAGE] * 4)).propose(state).cfg

    assert fallback(short) != fallback(longer)


def test_fallback_config_is_factor_consistent(space: DesignSpace) -> None:
    p = Harness(space, ScriptedClient([GARBAGE] * 4)).propose(RunState())
    assert p.candidate_source == "fallback_random" and space.contains(p.cfg)


def test_fallback_is_the_only_non_llm_source(space: DesignSpace, checker) -> None:
    """Tanpa heuristik lain: setiap proposal adalah jawaban LLM yang lolos parser atau fallback."""
    h = Harness(space, ScriptedClient([VALID_JSON[0], GARBAGE, GARBAGE, GARBAGE, GARBAGE]))
    state = RunState()
    for _ in range(2):
        p = h.propose(state)
        from tests.llm_helpers import result_for

        state.add(p, result_for(checker, p.cfg, 1.0e6))
    assert [s.proposal.candidate_source for s in state.history] == ["llm", "fallback_random"]


# ------------------------------------------------------------------------ kegagalan API
def _err(status: int | None = 429, *, retryable: bool = True) -> LLMAPIError:
    return LLMAPIError(f"api {status}", retryable=retryable, status=status)


def test_retryable_api_errors_are_retried_with_backoff_and_logged(space: DesignSpace) -> None:
    h = Harness(space, ScriptedClient([_err(429), _err(503), VALID_JSON[0]], model="m"))
    p = h.propose(RunState())
    assert p.candidate_source == "llm" and p.llm_meta["llm_retries"] == 2  # type: ignore[index]
    assert h.sleeps == [1.0, 2.0]
    assert [e["parse_status"] for e in h.log] == ["api_error", "api_error", "ok"]
    for e in h.log[:2]:
        validate_llm_log_entry(e)
        assert e["response_raw"] is None and e["parsed_config"] is None
        assert e["prompt_tokens"] is None and e["completion_tokens"] is None
        assert e["latency_s"] is None and e["model"] == "m"
    assert all(c[0] == h.client.calls[0][0] for c in h.client.calls)  # prompt sama saat retry API


def test_api_retries_exhausted_aborts_the_run(space: DesignSpace) -> None:
    h = Harness(space, ScriptedClient([_err(503)] * 4))
    with pytest.raises(LLMAPIError):
        h.propose(RunState())
    assert len(h.client.calls) == 4  # awal + 3 retry
    assert [e["attempt"] for e in h.log] == [1, 2, 3, 4]
    assert {e["parse_status"] for e in h.log} == {"api_error"}
    assert h.sleeps == [1.0, 2.0, 4.0]  # tidak tidur setelah percobaan terakhir


def test_backoff_base_is_configurable(space: DesignSpace) -> None:
    h = Harness(space, ScriptedClient([_err(), _err(), _err(), VALID_JSON[0]]), backoff_base_s=0.5)
    h.propose(RunState())
    assert h.sleeps == [0.5, 1.0, 2.0]


def test_non_retryable_api_error_aborts_immediately(space: DesignSpace) -> None:
    h = Harness(space, ScriptedClient([_err(401, retryable=False), VALID_JSON[0]]))
    with pytest.raises(LLMAPIError) as info:
        h.propose(RunState())
    assert info.value.status == 401 and len(h.client.calls) == 1
    assert h.sleeps == [] and [e["parse_status"] for e in h.log] == ["api_error"]


def test_api_and_parse_failures_use_independent_budgets(space: DesignSpace) -> None:
    answers = [GARBAGE, _err(), GARBAGE, _err(), OUT_OF_DOMAIN, _err(), VALID_JSON[0]]
    h = Harness(space, ScriptedClient(answers))
    p = h.propose(RunState())
    assert p.candidate_source == "llm" and p.llm_meta["llm_retries"] == 6  # type: ignore[index]
    # retry API mengulang prompt yang sama dengan percobaan sebelumnya (umpan balik tetap)
    calls = [c[0] for c in h.client.calls]
    assert calls[2].startswith(calls[0])
    assert calls[2] == calls[1]  # API error retry = prompt identik (umpan balik GARBAGE)


def test_api_failures_never_fall_back_to_random(space: DesignSpace) -> None:
    h = Harness(space, ScriptedClient([_err(500)] * 4))
    with pytest.raises(LLMAPIError):
        h.propose(RunState())  # tidak ada Proposal fallback_random untuk kegagalan API


def test_unexpected_exceptions_propagate_without_logging_or_fallback(space: DesignSpace) -> None:
    class Buggy:
        is_scripted = True
        model = "m"

        def complete(self, prompt: str, temperature: float) -> LLMResponse:
            raise ValueError("bug di klien")

    h = Harness(space, Buggy())
    with pytest.raises(ValueError, match="bug di klien"):
        h.propose(RunState())
    assert h.log == [] and h.sleeps == []


def test_tokens_are_none_when_the_client_reports_none(space: DesignSpace) -> None:
    class NoUsage:
        is_scripted = True
        model = "m"

        def complete(self, prompt: str, temperature: float) -> LLMResponse:
            return LLMResponse(text=VALID_JSON[0], model="m-actual")

    p = Harness(space, NoUsage()).propose(RunState())
    assert p.llm_meta == {
        "llm_model": "m-actual", "prompt_tokens": None, "completion_tokens": None, "llm_retries": 0,
    }  # fmt: skip


# ------------------------------------------------------------------------------ log sink
def test_propose_without_a_log_sink_fails_loudly(space: DesignSpace) -> None:
    proposer = LLMProposer(
        space, ScriptedClient([VALID_JSON[0]]), run_id=RUN_ID, seed=1, method_idx=2,
        temperature=0.7, with_diagnosis=True,
    )  # fmt: skip
    with pytest.raises(RuntimeError, match="llm_log"):
        proposer.propose(RunState(), 1)


def test_bind_log_attaches_the_sink_later(space: DesignSpace) -> None:
    proposer = LLMProposer(
        space, ScriptedClient([VALID_JSON[0]]), run_id=RUN_ID, seed=1, method_idx=2,
        temperature=0.7, with_diagnosis=True,
    )  # fmt: skip
    sink: list[dict[str, Any]] = []
    proposer.bind_log(sink.append)
    proposer.propose(RunState(), 1)
    assert len(sink) == 1


def test_entries_are_valid_in_a_real_run_store(space: DesignSpace, checker, tmp_path: Path) -> None:
    store = RunStore(tmp_path)
    store.ensure_files()
    h = Harness(space, ScriptedClient([GARBAGE, _err(), OUT_OF_DOMAIN, VALID_JSON[0]]),
                log=store.append_llm_log)  # fmt: skip
    h.propose(_repair_state(checker))
    entries = store.read_llm_log()  # membaca ulang = validasi skema
    assert [e["parse_status"] for e in entries] == [
        "json_error",
        "api_error",
        "out_of_domain",
        "ok",
    ]
    assert {e["run_id"] for e in entries} == {RUN_ID}


# ------------------------------------------------------------------------- keamanan kunci
def test_api_key_never_reaches_log_or_exceptions(space: DesignSpace) -> None:
    leaky = errors.ClientError(
        429,
        {"error": {"message": f"quota exceeded for key {SECRET}", "status": "RESOURCE_EXHAUSTED"}},
    )
    sdk = FakeSdk(leaky)
    client = GeminiClient("gemini-req", api_key=SECRET, sdk_client=sdk)
    h = Harness(space, client)
    with pytest.raises(LLMAPIError) as info:
        h.propose(RunState())
    assert len(sdk.models.calls) == 4  # SDK dipanggil 4x: retry dikelola agen, bukan SDK
    blob = json.dumps(h.log) + str(info.value) + repr(info.value) + repr(client)
    assert SECRET not in blob


def test_gemini_429_twice_then_success_end_to_end(space: DesignSpace) -> None:
    behaviours = [
        errors.ClientError(
            429, {"error": {"message": "slow down", "status": "RESOURCE_EXHAUSTED"}}
        ),
        errors.ServerError(503, {"error": {"message": "busy", "status": "UNAVAILABLE"}}),
        _response(
            VALID_JSON[0], prompt_token_count=50, candidates_token_count=10, version="gemini-routed"
        ),  # fmt: skip
    ]
    sdk = FakeSdk(None)
    it = iter(behaviours)

    def generate(**kwargs: Any) -> Any:
        b = next(it)
        if isinstance(b, BaseException):
            raise b
        return b

    sdk.models.generate_content = generate  # type: ignore[method-assign]
    h = Harness(space, GeminiClient("gemini-req", api_key=SECRET, sdk_client=sdk))
    p = h.propose(RunState())
    assert p.llm_meta["llm_model"] == "gemini-routed"  # model yang benar-benar menjawab  # type: ignore[index]
    assert p.llm_meta["prompt_tokens"] == 50 and p.llm_meta["llm_retries"] == 2  # type: ignore[index]
    assert [e["parse_status"] for e in h.log] == ["api_error", "api_error", "ok"]
    assert h.log[0]["model"] == "gemini-req"  # kegagalan: hanya model yang diminta yang diketahui


# -------------------------------------------------------------------------------- cache
def test_cache_makes_a_repeated_iteration_identical_without_a_second_api_call(
    space: DesignSpace, checker, tmp_path: Path
) -> None:
    """Skenario resume: iterasi yang sama diminta lagi dan harus menghasilkan proposal sama."""
    state = _repair_state(checker)
    first = Harness(space, CachingClient(ScriptedClient([VALID_JSON[0]], model="m"),
                                         ResponseCache(tmp_path)))  # fmt: skip
    a = first.propose(state)
    empty_inner = ScriptedClient([], model="m")  # tidak boleh dipanggil
    second = Harness(space, CachingClient(empty_inner, ResponseCache(tmp_path)))
    b = second.propose(state)
    assert a == b and empty_inner.calls == []


def test_parse_is_what_decides_acceptance(space: DesignSpace) -> None:
    """Konsistensi: proposal sukses = jawaban yang diterima `parse_response` apa adanya."""
    p = Harness(space, ScriptedClient([VALID_JSON[3]])).propose(RunState())
    assert parse_response(VALID_JSON[3], space, frozenset()).cfg == p.cfg
