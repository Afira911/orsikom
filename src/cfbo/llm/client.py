"""Klien LLM (brief §6, M7). Milik Orang 2.

- `ScriptedClient`: jawaban berurutan, hanya untuk tes/sanity; `is_scripted=True` (pilot/full
  menolaknya). Item berupa pengecualian akan dilempar (mensimulasikan kegagalan API).
- `ResponseCache` + `CachingClient`: cache respons berkas, kunci = sha256 dari (iter, attempt,
  prompt, model, temperature). Pemanggil wajib memakai `at(iter, attempt)`. Resume menghasilkan
  jawaban yang sama, sedangkan retry selalu memanggil model lagi.
- `GeminiClient`: pembungkus `google-genai` (`models.generate_content`). Satu panggilan per
  `complete`; TIDAK ada retry di sini: retry dikelola dan dicatat agen (`LLMProposer`). Retry
  bawaan SDK (default 5 percobaan) dimatikan dengan `attempts=1` agar tak ada percobaan tersembunyi.

Keamanan kunci: kunci hanya dibaca dari `GEMINI_API_KEY` (atau argumen), tak pernah ada di
`repr`, pesan galat, log, maupun cache; pesan galat SDK disamarkan dan rantai pengecualian
asli tidak diteruskan (`from None`) karena dapat memuat kunci.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from cfbo.contracts import LLMClient, LLMResponse
from cfbo.space import DesignSpace

KEY_ENV = "GEMINI_API_KEY"


@functools.cache
def _transport_errors() -> tuple[type[BaseException], ...]:
    """Kelas pengecualian jaringan yang layak diulang.

    Pustaka HTTP SDK bergantung versi: `httpx` (versi lama) atau `httpx2` (namespace terpisah,
    kelasnya bukan turunan `httpx`). Dikumpulkan dari yang terpasang, bukan diimpor langsung.
    """
    classes: list[type[BaseException]] = [TimeoutError, ConnectionError]
    for name in ("httpx", "httpx2"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        classes += [module.TimeoutException, module.TransportError]
    return tuple(classes)


class LLMAPIError(RuntimeError):
    """Panggilan API gagal. `retryable` = layak dicoba ulang (timeout, 408, 429, 5xx, jaringan)."""

    def __init__(self, message: str, *, retryable: bool, status: int | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status = status


class LLMConfigError(RuntimeError):
    """Konfigurasi klien tidak lengkap (mis. kunci API belum diatur)."""


class ScriptExhaustedError(RuntimeError):
    """ScriptedClient kehabisan jawaban."""


# --------------------------------------------------------------------------------- scripted
class ScriptedClient:
    """Klien berskrip: mengembalikan jawaban berurutan; gagal keras bila habis."""

    is_scripted = True

    def __init__(self, responses: Sequence[str | BaseException], model: str = "scripted") -> None:
        self._responses = list(responses)
        self.model = model
        self._i = 0
        self.calls: list[tuple[str, float]] = []

    def complete(self, prompt: str, temperature: float) -> LLMResponse:
        self.calls.append((prompt, temperature))
        if self._i >= len(self._responses):
            raise ScriptExhaustedError("ScriptedClient kehabisan jawaban")
        item = self._responses[self._i]
        self._i += 1
        if isinstance(item, BaseException):
            raise item
        return LLMResponse(
            text=item,
            model=self.model,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(item.split()),
            latency_s=0.0,
        )


class ScriptedSanityClient:
    """Klien berskrip untuk `cfbo sanity` tanpa API: config acak yang ditentukan oleh prompt.

    Tidak punya keadaan, sehingga resume menghasilkan jawaban yang sama. Bukan LLM; hasilnya
    hanya menguji pipa.
    """

    is_scripted = True
    model = "scripted"

    def __init__(self, space: DesignSpace) -> None:
        self._space = space

    def complete(self, prompt: str, temperature: float) -> LLMResponse:
        seed = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:8], "big")
        text = self._space.sample(np.random.default_rng(seed)).to_json()
        return LLMResponse(
            text=text, model=self.model, prompt_tokens=None, completion_tokens=None, latency_s=0.0
        )


# ----------------------------------------------------------------------------------- cache
class ResponseCache:
    """Cache respons satu-berkas-per-kunci di `directory`."""

    def __init__(self, directory: Path | str) -> None:
        self._dir = Path(directory)

    @staticmethod
    def key(prompt: str, model: str, temperature: float, *, iteration: int, attempt: int) -> str:
        """sha256 atas JSON [iter, attempt, prompt, model, temperature] (brief §6)."""
        canon = json.dumps([iteration, attempt, prompt, model, temperature])
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self._dir / f"{key}.json"

    def get(self, key: str) -> LLMResponse | None:
        path = self._path(key)
        if not path.exists():
            return None
        try:
            return LLMResponse.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise ValueError(f"entri cache rusak: {path}") from exc

    def put(self, key: str, response: LLMResponse) -> None:
        self._dir.mkdir(parents=True, exist_ok=True)
        path = self._path(key)
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write(response.model_dump_json())
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


class CachingClient:
    """Membungkus klien lain dengan cache respons. Kegagalan tidak di-cache."""

    def __init__(self, inner: Any, cache: ResponseCache) -> None:
        self._inner = inner
        self._cache = cache

    @property
    def is_scripted(self) -> bool:
        return bool(self._inner.is_scripted)

    @property
    def model(self) -> str:
        return str(self._inner.model)

    def at(self, iteration: int, attempt: int) -> LLMClient:
        """Klien untuk satu percobaan: (iter, attempt) ikut menjadi kunci cache."""
        return _CachedAttempt(self._inner, self._cache, iteration, attempt)


class _CachedAttempt:
    def __init__(self, inner: Any, cache: ResponseCache, iteration: int, attempt: int) -> None:
        self._inner = inner
        self._cache = cache
        self._iteration = iteration
        self._attempt = attempt
        self.is_scripted = bool(inner.is_scripted)

    def complete(self, prompt: str, temperature: float) -> LLMResponse:
        key = ResponseCache.key(
            prompt,
            str(self._inner.model),
            temperature,
            iteration=self._iteration,
            attempt=self._attempt,
        )
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        response = self._inner.complete(prompt, temperature)
        self._cache.put(key, response)
        return response


# ------------------------------------------------------------------------------------ gemini
class GeminiClient:
    """Klien Gemini lewat `google-genai`; koneksi SDK dibuat malas (saat panggilan pertama)."""

    is_scripted = False

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        environ: Mapping[str, str] | None = None,
        thinking_level: str = "MEDIUM",
        timeout_s: float = 300.0,
        sdk_client: Any = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        env = os.environ if environ is None else environ
        key = api_key if api_key is not None else env.get(KEY_ENV, "")
        if not key or not key.strip():
            raise LLMConfigError(
                f"{KEY_ENV} belum diatur: buat kunci di Google AI Studio lalu simpan di variabel "
                f"lingkungan {KEY_ENV} (jangan taruh di berkas proyek)"
            )
        self.model = model
        self.thinking_level = thinking_level
        self._key = key
        self._timeout_ms = int(timeout_s * 1000)
        self._sdk: Any = sdk_client
        self._clock = clock

    def __repr__(self) -> str:
        return f"GeminiClient(model={self.model!r}, api_key=***)"

    def _redact(self, text: str) -> str:
        return text.replace(self._key, "***")

    def _client(self) -> Any:
        if self._sdk is None:
            from google import genai
            from google.genai import types

            self._sdk = genai.Client(
                api_key=self._key,  # eksplisit: tidak bergantung pada GOOGLE_API_KEY milik SDK
                http_options=types.HttpOptions(
                    timeout=self._timeout_ms,
                    retry_options=types.HttpRetryOptions(attempts=1),  # retry dikelola agen
                ),
            )
        return self._sdk

    def complete(self, prompt: str, temperature: float) -> LLMResponse:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            temperature=temperature,
            thinking_config=types.ThinkingConfig(thinking_level=self.thinking_level),
            http_options=types.HttpOptions(timeout=self._timeout_ms),
        )
        sdk = self._client()
        t0 = self._clock()
        try:
            response = sdk.models.generate_content(model=self.model, contents=prompt, config=config)
        except errors.APIError as exc:
            code = int(exc.code)
            retryable = code in (408, 429) or code >= 500
            message = self._redact(f"Gemini API {code} {exc.status}: {exc.message}")
            raise LLMAPIError(message, retryable=retryable, status=code) from None
        except _transport_errors() as exc:
            message = self._redact(f"{type(exc).__name__}: {exc}")
            raise LLMAPIError(message, retryable=True) from None
        latency = self._clock() - t0

        usage = response.usage_metadata
        prompt_tokens = getattr(usage, "prompt_token_count", None)
        candidates = getattr(usage, "candidates_token_count", None)
        thoughts = getattr(usage, "thoughts_token_count", None)
        # Token pikiran (thinking) ditagih sebagai keluaran, jadi dihitung sebagai completion.
        completion = (
            None if candidates is None and thoughts is None else (candidates or 0) + (thoughts or 0)
        )
        return LLMResponse(
            text=response.text or "",
            model=response.model_version or self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion,
            latency_s=latency,
        )
