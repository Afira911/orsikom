"""Parser jawaban LLM (brief §6, M7). Murni, tanpa I/O. Milik Orang 2.

Status: `ok`, `json_error` (bukan objek JSON dengan tepat 11 kunci), `out_of_domain` (opsi
kategorikal tak terdaftar atau tile bukan bilangan bulat positif), `duplicate` (sudah dievaluasi).
Config dengan tile yang tak habis membagi dimensi BUKAN out_of_domain (keputusan M2 #1, v3.2):
tetap diterima dan akan mendapat diagnosis FACTORS dari ConstraintChecker.

Pembungkus kode markdown (```json ... ```) dan spasi di sekitar objek ditoleransi; teks lain di
luar objek ditolak sebagai json_error. Pesan umpan balik (`detail`) sama untuk kedua lengan
eksperimen dan tidak pernah memuat informasi diagnosis.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

from cfbo.contracts import DesignConfig
from cfbo.space import DesignSpace

ParseStatus = Literal["ok", "json_error", "out_of_domain", "duplicate"]

KEYS = ("tm1", "tn1", "tk1", "tm2", "tn2", "tk2", "loop_order", "px", "py", "b_l1", "b_l2")
TILE_KEYS = ("tm1", "tn1", "tk1", "tm2", "tn2", "tk2")
_FENCE = re.compile(r"```[A-Za-z]*[ \t]*\n?(.*?)\n?```", re.DOTALL)


@dataclass(frozen=True)
class ParseResult:
    status: ParseStatus
    cfg: DesignConfig | None = None
    parsed: dict[str, Any] | None = None  # objek JSON hasil urai (untuk llm_log), bila ada
    detail: str = ""  # umpan balik untuk retry; kosong bila ok


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _extract(text: str) -> str:
    stripped = text.strip()
    fenced = _FENCE.fullmatch(stripped)
    return fenced.group(1).strip() if fenced else stripped


def parse_response(text: str, space: DesignSpace, tried_hashes: frozenset[str]) -> ParseResult:
    try:
        obj = json.loads(_extract(text))
    except json.JSONDecodeError as exc:
        return ParseResult(
            "json_error", detail=f"The reply is not valid JSON ({exc.msg} at char {exc.pos})."
        )
    if not isinstance(obj, dict):
        return ParseResult("json_error", detail="The reply must be a single JSON object.")

    missing = [k for k in KEYS if k not in obj]
    extra = sorted(k for k in obj if k not in KEYS)
    if missing or extra:
        return ParseResult(
            "json_error",
            parsed=obj,
            detail=(
                f"The JSON object must have exactly these keys: {', '.join(KEYS)}. "
                f"Missing: {missing or 'none'}; unexpected: {extra or 'none'}."
            ),
        )

    def out(detail: str) -> ParseResult:
        return ParseResult("out_of_domain", parsed=obj, detail=detail)

    for k in TILE_KEYS:
        if not _is_int(obj[k]) or obj[k] <= 0:
            return out(f"{k} must be a positive integer.")
    for k in ("px", "py", "b_l1", "b_l2"):
        if not _is_int(obj[k]):
            return out(f"{k} must be an integer taken from the allowed options.")
    arch = space.arch
    if not isinstance(obj["loop_order"], str) or obj["loop_order"] not in arch.loop_orders:
        return out(f"loop_order must be one of {list(arch.loop_orders)}.")
    if [obj["px"], obj["py"]] not in [list(p) for p in arch.pe_array_options]:
        return out(f"(px, py) must be one of {[list(p) for p in arch.pe_array_options]}.")
    if obj["b_l1"] not in arch.b_l1_options:
        return out(f"b_l1 must be one of {list(arch.b_l1_options)}.")
    if obj["b_l2"] not in arch.b_l2_options:
        return out(f"b_l2 must be one of {list(arch.b_l2_options)}.")

    cfg = DesignConfig(**{k: obj[k] for k in KEYS})
    if not space.options_ok(cfg):  # penentu akhir; pemeriksaan di atas hanya untuk pesan spesifik
        return out("loop_order, (px, py), b_l1 and b_l2 must be allowed options.")
    if cfg.config_hash() in tried_hashes:
        return ParseResult(
            "duplicate",
            cfg=cfg,
            parsed=obj,
            detail="This configuration was already evaluated; propose a different one.",
        )
    return ParseResult("ok", cfg=cfg, parsed=obj)
