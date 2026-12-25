"""Agen LLM: `LLMProposer` (brief §6, M7). Milik Orang 2.

Satu iterasi = satu kandidat dari LLM. Mode REPAIR bila langkah terakhir invalid, selain itu
EXPLORE. Kebijakan kegagalan, dengan "retry 3x" dibaca sebagai 1 percobaan awal + 3 retry:

- Jawaban rusak (`json_error`, `out_of_domain`, `duplicate`): retry maksimal 3x dengan pesan
  kesalahan; bila tetap gagal, sampel acak factor-consistent bertanda `fallback_random`
  (`is_repair=False`, supaya keberhasilan sampel acak tidak terhitung sebagai repair LLM).
- Kegagalan API/jaringan yang dapat diulang (timeout, 408, 429, 5xx): retry maksimal 3x dengan
  backoff eksponensial, lalu `LLMAPIError` dilempar (run berstatus aborted). Tidak ada fallback
  acak untuk kegagalan API; kegagalan yang tak dapat diulang (mis. 401) dilempar segera.
- Pengecualian lain (bug) merambat tanpa dicatat dan tanpa fallback.

Kedua anggaran retry terpisah. Setiap percobaan, berhasil atau tidak, dicatat ke `llm_log`
lewat sink yang harus dipasang (`log=` atau `bind_log`); tanpa sink, `propose` gagal keras.
Tidak ada heuristik lain: kandidat selalu jawaban LLM yang lolos parser atau fallback_random.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from typing import Any

from cfbo.contracts import LLMClient, Proposal, RunState
from cfbo.llm.client import LLMAPIError
from cfbo.llm.parse import parse_response
from cfbo.llm.prompts import Mode, build_prompt
from cfbo.optimizers.base import iteration_rng
from cfbo.space import DesignSpace

LogSink = Callable[[Mapping[str, Any]], None]


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _total(values: list[int | None]) -> int | None:
    present = [v for v in values if v is not None]
    return sum(present) if present else None


class LLMProposer:
    def __init__(
        self,
        space: DesignSpace,
        client: LLMClient,
        *,
        run_id: str,
        seed: int,
        method_idx: int,
        temperature: float,
        with_diagnosis: bool,
        max_parse_retries: int = 3,
        max_api_retries: int = 3,
        backoff_base_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], str] = _utc_now,
        log: LogSink | None = None,
    ) -> None:
        self._space = space
        self._client = client
        self._run_id = run_id
        self._seed = seed
        self._method_idx = method_idx
        self._temperature = temperature
        self.with_diagnosis = with_diagnosis
        self._max_parse = max_parse_retries
        self._max_api = max_api_retries
        self._backoff = backoff_base_s
        self._sleep = sleep
        self._now = now
        self._log = log

    def bind_log(self, sink: LogSink) -> None:
        """Pasang sink llm_log (mis. `RunStore.append_llm_log`)."""
        self._log = sink

    def _emit(self, **fields: Any) -> None:
        assert self._log is not None
        self._log({"run_id": self._run_id, "temperature": self._temperature, **fields})

    def propose(self, state: RunState, it: int) -> Proposal:
        if self._log is None:
            raise RuntimeError("LLMProposer belum terikat ke llm_log: pasang log= atau bind_log()")
        if it != len(state.history) + 1:
            raise ValueError(f"iterasi {it} tidak mengikuti riwayat ({len(state.history)} langkah)")
        last = state.history[-1] if state.history else None
        repair = last is not None and not last.result.valid
        mode: Mode = "REPAIR" if repair else "EXPLORE"
        parent_iter = last.iter if repair and last is not None else None

        attempt = parse_failures = api_failures = 0
        feedback: str | None = None
        prompt_tokens: list[int | None] = []
        completion_tokens: list[int | None] = []
        model_used = str(getattr(self._client, "model", "unknown"))

        while True:
            attempt += 1
            prompt = build_prompt(
                self._space, state, mode=mode, with_diagnosis=self.with_diagnosis,
                retry_feedback=feedback,
            )  # fmt: skip
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            base = {"iter": it, "attempt": attempt, "mode": mode, "prompt": prompt,
                    "prompt_sha256": digest}  # fmt: skip
            at = getattr(self._client, "at", None)  # CachingClient: kunci per percobaan
            client = self._client if at is None else at(it, attempt)
            try:
                resp = client.complete(prompt, self._temperature)
            except LLMAPIError as exc:
                self._emit(
                    **base, response_raw=None, parse_status="api_error", parsed_config=None,
                    model=model_used, prompt_tokens=None, completion_tokens=None,
                    latency_s=None, timestamp_utc=self._now(),
                )  # fmt: skip
                api_failures += 1
                if not exc.retryable or api_failures > self._max_api:
                    raise
                self._sleep(self._backoff * 2 ** (api_failures - 1))
                continue

            result = parse_response(resp.text, self._space, state.tried_hashes)
            model_used = resp.model
            prompt_tokens.append(resp.prompt_tokens)
            completion_tokens.append(resp.completion_tokens)
            self._emit(
                **base, response_raw=resp.text, parse_status=result.status,
                parsed_config=result.parsed, model=resp.model, prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens, latency_s=resp.latency_s,
                timestamp_utc=self._now(),
            )  # fmt: skip
            meta = {
                "llm_model": model_used,
                "prompt_tokens": _total(prompt_tokens),
                "completion_tokens": _total(completion_tokens),
                "llm_retries": attempt - 1,
            }
            if result.status == "ok":
                assert result.cfg is not None
                return Proposal(
                    cfg=result.cfg, stage="llm", candidate_source="llm", is_repair=repair,
                    parent_iter=parent_iter, llm_meta=meta,
                )  # fmt: skip
            parse_failures += 1
            if parse_failures > self._max_parse:
                break
            feedback = result.detail

        rng = iteration_rng(self._seed, self._method_idx, it)
        (cfg,) = self._space.candidates(1, rng, exclude=state.tried_hashes)
        return Proposal(cfg=cfg, stage="llm", candidate_source="fallback_random", llm_meta=meta)
