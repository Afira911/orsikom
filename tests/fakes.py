"""Pengganti untuk tes: FakeEvaluator deterministik dan ScriptedClient.

Hanya untuk tes. ScriptedClient ditolak di pilot/full (brief §6) lewat `is_scripted`.
"""

from __future__ import annotations

from collections.abc import Sequence

from cfbo.contracts import (
    DesignConfig,
    Diagnostic,
    EvalResult,
    LLMResponse,
    violation_severity,
)


class FakeEvaluator:
    """Deterministik dari hash config; ~25% invalid dengan Diagnostic nyata (L1_RF_OVERFLOW)."""

    name = "fake"

    def evaluate(self, cfg: DesignConfig) -> EvalResult:
        h = int(cfg.config_hash(), 16)
        if h % 4 == 0:
            capacity = float(cfg.b_l1)
            excess = 0.05 * (1 + (h >> 8) % 40)  # 0.05 .. 2.0
            required = capacity * (1.0 + excess)
            diag = Diagnostic(
                code="L1_RF_OVERFLOW",
                level="L1_RF",
                tensor=("A", "B", "C")[(h >> 16) % 3],
                required=required,
                capacity=capacity,
                unit="B",
                excess_ratio=required / capacity - 1.0,
                breakdown={"A": required * 0.25, "B": required * 0.25, "C": required * 0.5},
                raw_message=None,
            )
            return EvalResult(
                valid=False,
                diagnostics=[diag],
                violation_severity=violation_severity([diag]),
                backend=self.name,
                eval_time_s=0.0,
            )
        energy = 1.0 + (h % 10_000) / 100.0
        latency = 1_000.0 + float((h >> 20) % 90_000)
        return EvalResult(
            valid=True,
            diagnostics=[],
            violation_severity=0.0,
            energy_uj=energy,
            latency_cycles=latency,
            area_mm2=1.0 + ((h >> 4) % 300) / 100.0,
            edp=energy * latency,
            backend=self.name,
            eval_time_s=0.0,
        )


class ScriptedClient:
    """Klien LLM berskrip: mengembalikan jawaban berurutan; gagal keras bila habis."""

    is_scripted = True

    def __init__(self, responses: Sequence[str], model: str = "scripted") -> None:
        self._responses = list(responses)
        self._model = model
        self._i = 0
        self.calls: list[tuple[str, float]] = []

    def complete(self, prompt: str, temperature: float) -> LLMResponse:
        self.calls.append((prompt, temperature))
        if self._i >= len(self._responses):
            raise RuntimeError("ScriptedClient kehabisan jawaban")
        text = self._responses[self._i]
        self._i += 1
        return LLMResponse(
            text=text,
            model=self._model,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            latency_s=0.0,
        )
