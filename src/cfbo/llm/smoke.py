"""Smoke test satu panggilan Gemini (brief M7: `scripts/llm_smoke.py`). Milik Orang 2.

Mengirim SATU prompt EXPLORE sungguhan (workload resnet, riwayat kosong) dan melaporkan model
yang diminta vs yang benar-benar menjawab, token, latensi, dan hasil parser. Kunci dibaca dari
`GEMINI_API_KEY` dan tidak pernah dicetak. Kode keluar: 0 sukses · 1 panggilan/parse gagal ·
2 konfigurasi (kunci/berkas) salah.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from cfbo.contracts import LLMClient, RunState
from cfbo.llm.client import GeminiClient, LLMAPIError, LLMConfigError
from cfbo.llm.parse import parse_response
from cfbo.llm.prompts import build_prompt
from cfbo.runner import ConfigError, load_arch, load_experiment, load_workload
from cfbo.space import DesignSpace

ClientFactory = Callable[[str, str, Mapping[str, str]], LLMClient]


def _default_factory(model: str, thinking_level: str, environ: Mapping[str, str]) -> LLMClient:
    return GeminiClient(model, thinking_level=thinking_level, environ=environ)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm_smoke",
        description=(
            "Satu panggilan Gemini nyata. Kunci dibaca dari variabel lingkungan GEMINI_API_KEY "
            "dan tidak pernah dicetak."
        ),
    )
    p.add_argument("--model", help="default: llm.model di configs/experiments/sanity.yaml")
    p.add_argument("--configs-dir", type=Path, default=Path("configs"))
    p.add_argument("--workload", default="resnet50_conv3x")
    p.add_argument("--temperature", type=float, default=0.7)
    return p


def _err(message: str) -> None:
    sys.stderr.write(f"cfbo: {message}\n")


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: ClientFactory | None = None,
    environ: Mapping[str, str] | None = None,
) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    env = os.environ if environ is None else environ
    try:
        arch = load_arch(args.configs_dir / "arch.yaml")
        workload = load_workload(args.configs_dir, args.workload)
        llm = load_experiment(args.configs_dir / "experiments" / "sanity.yaml").llm
        model = args.model or llm.model
    except ConfigError as exc:
        _err(str(exc))
        return 2
    try:
        client = (client_factory or _default_factory)(model, llm.thinking_level, env)
    except LLMConfigError as exc:
        _err(str(exc))
        return 2

    space = DesignSpace(workload, arch)
    prompt = build_prompt(space, RunState(), mode="EXPLORE", with_diagnosis=True)
    try:
        resp = client.complete(prompt, args.temperature)
    except LLMAPIError as exc:
        _err(f"panggilan gagal (status {exc.status}, dapat diulang: {exc.retryable}): {exc}")
        return 1

    out: Any = sys.stdout
    out.write(f"model diminta   : {model}\nmodel menjawab  : {resp.model}\n")
    out.write(f"thinking level  : {llm.thinking_level}\n")
    if resp.model != model:
        out.write(
            f"PERINGATAN: model yang menjawab ({resp.model}) berbeda dari yang diminta ({model}); "
            "catat model yang menjawab di naskah.\n"
        )
    out.write(
        f"tokens          : prompt={resp.prompt_tokens} completion={resp.completion_tokens}\n"
        f"latency         : {resp.latency_s} s\n"
    )
    result = parse_response(resp.text, space, frozenset())
    if result.status == "ok":
        assert result.cfg is not None
        out.write(f"parse: ok\nconfig          : {result.cfg.to_json()}\n")
        return 0
    out.write(f"parse: {result.status} - {result.detail}\njawaban mentah  : {resp.text[:500]}\n")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
