"""Tes llm/smoke.py dan scripts/llm_smoke.py (M7): satu panggilan nyata, tanpa membocorkan kunci."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors

from cfbo.contracts import LLMResponse
from cfbo.llm.client import GeminiClient, LLMAPIError, ScriptedClient
from cfbo.llm.smoke import main
from tests.llm_helpers import VALID_JSON
from tests.test_llm_client import SECRET, FakeSdk

REPO = Path(__file__).resolve().parents[1]
ARGS = ["--model", "gemini-req", "--configs-dir", str(REPO / "configs")]


def _factory(client: Any):
    return lambda model, thinking_level, environ: client


def test_success_reports_model_tokens_latency_and_parse(capsys: pytest.CaptureFixture[str]) -> None:
    client = ScriptedClient([VALID_JSON[0]], model="gemini-req")
    assert main(ARGS, client_factory=_factory(client), environ={}) == 0
    out = capsys.readouterr().out
    assert "gemini-req" in out and "parse: ok" in out and "tokens" in out and "latency" in out
    assert VALID_JSON[0] in out
    assert "PERINGATAN" not in out


def test_warns_when_a_different_model_answered(capsys: pytest.CaptureFixture[str]) -> None:
    class Routed:
        is_scripted = False
        model = "gemini-req"

        def complete(self, prompt: str, temperature: float) -> LLMResponse:
            return LLMResponse(text=VALID_JSON[0], model="gemini-other", prompt_tokens=5,
                               completion_tokens=2, latency_s=0.4)  # fmt: skip

    assert main(ARGS, client_factory=_factory(Routed()), environ={}) == 0
    out = capsys.readouterr().out
    assert "PERINGATAN" in out and "gemini-other" in out and "gemini-req" in out


def test_missing_key_exits_2_with_instructions(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(ARGS, environ={}) == 2
    err = capsys.readouterr().err
    assert "GEMINI_API_KEY" in err


def test_api_error_exits_1_and_never_prints_the_key(capsys: pytest.CaptureFixture[str]) -> None:
    leaky = errors.ClientError(
        404, {"error": {"message": f"model not found (key {SECRET})", "status": "NOT_FOUND"}}
    )
    factory = lambda model, thinking_level, environ: GeminiClient(  # noqa: E731
        model, environ=environ, sdk_client=FakeSdk(leaky)
    )
    assert main(ARGS, client_factory=factory, environ={"GEMINI_API_KEY": SECRET}) == 1
    captured = capsys.readouterr()
    assert SECRET not in captured.out + captured.err
    assert "404" in captured.err


def test_parse_failure_exits_1_and_shows_the_raw_answer(capsys: pytest.CaptureFixture[str]) -> None:
    client = ScriptedClient(["sorry, I cannot do that"], model="gemini-req")
    assert main(ARGS, client_factory=_factory(client), environ={}) == 1
    out = capsys.readouterr().out
    assert "json_error" in out and "sorry, I cannot do that" in out


def test_api_failure_from_the_client_is_reported(capsys: pytest.CaptureFixture[str]) -> None:
    client = ScriptedClient([LLMAPIError("boom", retryable=True, status=503)], model="m")
    assert main(ARGS, client_factory=_factory(client), environ={}) == 1
    assert "503" in capsys.readouterr().err


def test_smoke_makes_exactly_one_call(capsys: pytest.CaptureFixture[str]) -> None:
    client = ScriptedClient([VALID_JSON[0]], model="m")
    main(ARGS, client_factory=_factory(client), environ={})
    assert len(client.calls) == 1  # satu panggilan, tanpa retry/loop yang menambah biaya


def test_wrapper_script_runs_and_documents_the_key() -> None:
    out = subprocess.run(
        [sys.executable, str(REPO / "scripts" / "llm_smoke.py"), "--help"],
        capture_output=True, text=True, check=False, cwd=REPO,
    )  # fmt: skip
    assert out.returncode == 0 and "GEMINI_API_KEY" in out.stdout
