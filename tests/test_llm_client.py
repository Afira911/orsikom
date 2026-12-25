"""Tes llm/client.py (M7): ScriptedClient, cache respons, GeminiClient (tanpa jaringan)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from google.genai import errors, types

from cfbo.contracts import LLMClient, LLMResponse
from cfbo.llm.client import (
    CachingClient,
    GeminiClient,
    LLMAPIError,
    LLMConfigError,
    ResponseCache,
    ScriptedClient,
    ScriptExhaustedError,
)

SECRET = "AIzaSy-SECRET-KEY-0123456789"


def _http() -> Any:
    """Pustaka HTTP yang dipakai SDK terpasang: `httpx` (lama) atau `httpx2` (baru)."""
    import importlib

    for name in ("httpx", "httpx2"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    pytest.skip("tak ada httpx/httpx2 terpasang")


# ------------------------------------------------------------------------- ScriptedClient
def test_scripted_returns_responses_in_order_and_records_calls() -> None:
    client = ScriptedClient(["a", "b"], model="scripted-x")
    assert isinstance(client, LLMClient) and client.is_scripted is True
    r1 = client.complete("p1", 0.7)
    r2 = client.complete("p2", 0.3)
    assert (r1.text, r2.text) == ("a", "b")
    assert r1.model == "scripted-x" and client.model == "scripted-x"
    assert client.calls == [("p1", 0.7), ("p2", 0.3)]
    assert r1.prompt_tokens == 1 and r1.completion_tokens == 1 and r1.latency_s == 0.0


def test_scripted_fails_loudly_when_exhausted() -> None:
    client = ScriptedClient(["only"])
    client.complete("p", 0.7)
    with pytest.raises(ScriptExhaustedError):
        client.complete("p", 0.7)


def test_scripted_can_raise_scripted_errors() -> None:
    boom = LLMAPIError("rate limited", retryable=True, status=429)
    client = ScriptedClient([boom, "ok"])
    with pytest.raises(LLMAPIError):
        client.complete("p", 0.7)
    assert client.complete("p", 0.7).text == "ok"  # kegagalan memakai satu slot


# ------------------------------------------------------------------------------- cache
def test_cache_key_is_sha256_over_iter_attempt_prompt_model_temperature() -> None:
    k = ResponseCache.key("hello", "m1", 0.7, iteration=1, attempt=1)
    assert k == ResponseCache.key("hello", "m1", 0.7, iteration=1, attempt=1)
    assert len(k) == 64 and int(k, 16) >= 0
    others = {
        ResponseCache.key("hello!", "m1", 0.7, iteration=1, attempt=1),
        ResponseCache.key("hello", "m2", 0.7, iteration=1, attempt=1),
        ResponseCache.key("hello", "m1", 0.8, iteration=1, attempt=1),
        ResponseCache.key("hello", "m1", 0.7, iteration=2, attempt=1),
        ResponseCache.key("hello", "m1", 0.7, iteration=1, attempt=2),
    }
    assert k not in others and len(others) == 5
    # tidak ambigu antar bidang (penyambungan naif "ab"+"c" vs "a"+"bc")
    assert ResponseCache.key("ab", "c", 0.7, iteration=1, attempt=1) != ResponseCache.key(
        "a", "bc", 0.7, iteration=1, attempt=1
    )
    expected = hashlib.sha256(json.dumps([1, 1, "hello", "m1", 0.7]).encode("utf-8")).hexdigest()
    assert k == expected


def test_cache_roundtrip_and_miss(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "cache")
    resp = LLMResponse(text="x", model="m", prompt_tokens=3, completion_tokens=4, latency_s=0.5)
    key = ResponseCache.key("p", "m", 0.7, iteration=1, attempt=1)
    assert cache.get(key) is None
    cache.put(key, resp)
    assert cache.get(key) == resp
    assert [p.suffix for p in (tmp_path / "cache").iterdir()] == [".json"]  # tanpa sisa .tmp


def test_cache_rejects_corrupt_entry_instead_of_ignoring_it(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path)
    key = ResponseCache.key("p", "m", 0.7, iteration=1, attempt=1)
    (tmp_path / f"{key}.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="cache"):
        cache.get(key)


def test_caching_client_serves_repeats_without_calling_inner(tmp_path: Path) -> None:
    inner = ScriptedClient(["one", "two", "three"], model="m")
    client = CachingClient(inner, ResponseCache(tmp_path))
    assert client.model == "m" and client.is_scripted is True
    assert client.at(1, 1).complete("p", 0.7).text == "one"
    assert client.at(1, 1).complete("p", 0.7).text == "one"  # cache hit
    assert len(inner.calls) == 1
    assert client.at(1, 1).complete("p", 0.3).text == "two"  # temperature berbeda -> miss
    assert client.at(1, 1).complete("q", 0.7).text == "three"  # prompt berbeda -> miss
    assert len(inner.calls) == 3


def test_caching_client_is_persistent_across_instances(tmp_path: Path) -> None:
    a = CachingClient(ScriptedClient(["first"], model="m"), ResponseCache(tmp_path))
    a.at(1, 1).complete("p", 0.7)
    b_inner = ScriptedClient([], model="m")  # tidak punya jawaban: harus dilayani dari cache
    b = CachingClient(b_inner, ResponseCache(tmp_path))
    assert b.at(1, 1).complete("p", 0.7).text == "first" and b_inner.calls == []


def test_caching_client_does_not_cache_failures(tmp_path: Path) -> None:
    inner = ScriptedClient([LLMAPIError("x", retryable=True), "ok"], model="m")
    client = CachingClient(inner, ResponseCache(tmp_path))
    with pytest.raises(LLMAPIError):
        client.at(1, 1).complete("p", 0.7)
    assert client.at(1, 1).complete("p", 0.7).text == "ok"


# ----------------------------------------------------------------------------- GeminiClient
class FakeModels:
    def __init__(self, behaviour: Any) -> None:
        self.behaviour = behaviour
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if isinstance(self.behaviour, BaseException):
            raise self.behaviour
        return self.behaviour


class FakeSdk:
    def __init__(self, behaviour: Any) -> None:
        self.models = FakeModels(behaviour)


def _response(
    text: str | None = '{"a":1}', *, version: str | None = "gemini-x-001", **usage: int | None
) -> types.GenerateContentResponse:
    """Objek respons SDK asli (bukan tiruan) agar pemetaan field teruji terhadap tipe SDK."""
    parts = [types.Part(text=text)] if text is not None else []
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=parts, role="model"))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(**usage),
        model_version=version,
    )


def _client(behaviour: Any, **kw: Any) -> tuple[GeminiClient, FakeSdk]:
    sdk = FakeSdk(behaviour)
    return GeminiClient("gemini-req", api_key=SECRET, sdk_client=sdk, **kw), sdk


def test_gemini_maps_response_fields_and_request() -> None:
    ticks = iter([10.0, 10.75])
    client, sdk = _client(
        _response(prompt_token_count=100, candidates_token_count=20, thoughts_token_count=5),
        timeout_s=30.0,
        clock=lambda: next(ticks),
    )
    assert client.is_scripted is False and client.model == "gemini-req"
    out = client.complete("the prompt", 0.7)
    assert out == LLMResponse(
        text='{"a":1}',
        model="gemini-x-001",
        prompt_tokens=100,
        completion_tokens=25,
        latency_s=0.75,
    )  # completion = kandidat + thinking (ditagih sebagai keluaran)
    (call,) = sdk.models.calls
    assert call["model"] == "gemini-req" and call["contents"] == "the prompt"
    assert call["config"].temperature == 0.7
    assert call["config"].http_options.timeout == 30000  # milidetik


def test_gemini_reports_the_model_that_actually_answered() -> None:
    client, _ = _client(_response(version="gemini-routed-9"))
    assert client.complete("p", 0.7).model == "gemini-routed-9"  # bukan model yang diminta


def test_gemini_falls_back_to_requested_model_when_api_reports_none() -> None:
    client, _ = _client(_response(version=None))
    assert client.complete("p", 0.7).model == "gemini-req"


def test_gemini_tokens_none_when_usage_missing() -> None:
    client, _ = _client(_response())
    out = client.complete("p", 0.7)
    assert out.prompt_tokens is None and out.completion_tokens is None


def test_gemini_empty_text_is_returned_as_empty_string_for_the_parser() -> None:
    client, _ = _client(_response(text=None))
    assert client.complete("p", 0.7).text == ""


@pytest.mark.parametrize(
    ("exc", "retryable", "status"),
    [
        (
            errors.ClientError(
                429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}}
            ),
            True,
            429,
        ),
        (errors.ClientError(408, {"error": {"message": "timeout", "status": "X"}}), True, 408),
        (
            errors.ServerError(503, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}}),
            True,
            503,
        ),
        (errors.ServerError(500, {"error": {"message": "boom", "status": "INTERNAL"}}), True, 500),
        (
            errors.ClientError(400, {"error": {"message": "bad", "status": "INVALID_ARGUMENT"}}),
            False,
            400,
        ),
        (
            errors.ClientError(401, {"error": {"message": "no", "status": "UNAUTHENTICATED"}}),
            False,
            401,
        ),
        (
            errors.ClientError(403, {"error": {"message": "no", "status": "PERMISSION_DENIED"}}),
            False,
            403,
        ),
        (
            errors.ClientError(404, {"error": {"message": "model", "status": "NOT_FOUND"}}),
            False,
            404,
        ),
        (_http().ReadTimeout("timed out"), True, None),
        (_http().ConnectError("refused"), True, None),
        (TimeoutError("t"), True, None),
        (ConnectionError("c"), True, None),
    ],
)
def test_gemini_classifies_errors(exc: BaseException, retryable: bool, status: int | None) -> None:
    client, _ = _client(exc)
    with pytest.raises(LLMAPIError) as info:
        client.complete("p", 0.7)
    assert info.value.retryable is retryable and info.value.status == status
    assert info.value.__cause__ is None and info.value.__suppress_context__  # rantai disembunyikan


def test_gemini_does_not_wrap_programming_errors() -> None:
    client, _ = _client(ValueError("bug"))
    with pytest.raises(ValueError, match="bug"):
        client.complete("p", 0.7)


def test_gemini_redacts_key_from_error_messages_repr_and_str() -> None:
    leaky = errors.ClientError(
        400, {"error": {"message": f"invalid key {SECRET}", "status": "INVALID_ARGUMENT"}}
    )
    client, _ = _client(leaky)
    with pytest.raises(LLMAPIError) as info:
        client.complete("p", 0.7)
    assert SECRET not in str(info.value) and "***" in str(info.value)
    assert SECRET not in repr(client) and SECRET not in str(client)
    assert SECRET not in repr(info.value)


def test_gemini_reads_key_from_gemini_api_key_not_google_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import google.genai as genai

    seen: dict[str, Any] = {}

    class SpyClient:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)
            self.models = FakeModels(_response())

    monkeypatch.setattr(genai, "Client", SpyClient)
    client = GeminiClient("m", environ={"GEMINI_API_KEY": "k-gemini", "GOOGLE_API_KEY": "k-google"})
    client.complete("p", 0.7)
    assert seen["api_key"] == "k-gemini"  # eksplisit: tidak jatuh ke GOOGLE_API_KEY milik SDK


def test_gemini_disables_sdk_internal_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """SDK bawaan mencoba ulang hingga 5x diam-diam; retry harus dikelola dan dicatat agen."""
    import google.genai as genai

    seen: dict[str, Any] = {}

    class SpyClient:
        def __init__(self, **kwargs: Any) -> None:
            seen.update(kwargs)
            self.models = FakeModels(_response())

    monkeypatch.setattr(genai, "Client", SpyClient)
    GeminiClient("m", api_key=SECRET, timeout_s=12.0).complete("p", 0.7)
    opts = seen["http_options"]
    assert opts.retry_options.attempts == 1
    assert opts.timeout == 12000


def test_gemini_missing_key_gives_a_clear_error_without_leaking() -> None:
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        GeminiClient("m", environ={})
    with pytest.raises(LLMConfigError, match="GEMINI_API_KEY"):
        GeminiClient("m", environ={"GEMINI_API_KEY": "  "})


def test_gemini_sdk_client_is_created_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    import google.genai as genai

    created: list[int] = []

    class SpyClient:
        def __init__(self, **kwargs: Any) -> None:
            created.append(1)
            self.models = FakeModels(_response())

    monkeypatch.setattr(genai, "Client", SpyClient)
    client = GeminiClient("m", api_key=SECRET)
    assert created == []  # konstruksi tidak membuat koneksi
    client.complete("p", 0.7)
    client.complete("p", 0.7)
    assert created == [1]


def test_transport_errors_cover_every_installed_http_library() -> None:
    """Klien tidak boleh mengimpor pustaka HTTP secara langsung (bergantung versi SDK)."""
    from cfbo.llm.client import _transport_errors

    classes = _transport_errors()
    assert TimeoutError in classes and ConnectionError in classes
    assert any(c.__module__.startswith("httpx") for c in classes)
    # tidak menangkap pengecualian sembarang: bug tetap merambat
    assert not any(issubclass(ValueError, c) for c in classes)
