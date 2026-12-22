"""Prompt LLM (brief §6, M7). Murni, tanpa I/O. Milik Orang 2.

Empat varian: {EXPLORE, REPAIR} x {tanpa diagnosis (nofb), dengan diagnosis (cf)}. Satu-satunya
beda antara kedua lengan adalah baris yang diawali `DIAGNOSIS`: membuang semua baris itu dari
prompt cf menghasilkan prompt nofb persis (dijaga tes). Teks selain baris itu, termasuk umpan
balik retry, identik untuk kedua lengan. Semua angka rumus berasal dari `ArchSpec` (satu sumber
dengan ConstraintChecker), bukan ditulis ulang di sini.
"""

from __future__ import annotations

from typing import Literal

from cfbo.contracts import ArchSpec, Diagnostic, RunState, Step
from cfbo.space import DesignSpace

Mode = Literal["EXPLORE", "REPAIR"]
DIAGNOSIS_PREFIX = "DIAGNOSIS"
TOP_VALID = 5
RECENT_INVALID = 5


def render_diagnosis(d: Diagnostic) -> str:
    """Satu baris diagnosis untuk satu pelanggaran (diawali `DIAGNOSIS`)."""
    head = f"{DIAGNOSIS_PREFIX}: {d.code} (level {d.level})"
    if d.required is None or d.capacity is None or d.excess_ratio is None:  # TIMELOOP
        parts = []
    else:
        unit = f" {d.unit}" if d.unit else ""
        parts = [
            f"required {d.required:g}{unit}",
            f"capacity {d.capacity:g}{unit}",
            f"excess_ratio {d.excess_ratio:.4f}",
        ]
        if d.tensor is not None:
            parts.append(f"largest contributor: tensor {d.tensor}")
        if d.breakdown:
            parts.append("breakdown: " + ", ".join(f"{k}={v:g}" for k, v in d.breakdown.items()))
    if d.raw_message:
        parts.append(f'message: "{d.raw_message}"')
    return head + (": " + ", ".join(parts) if parts else "")


def _constraints(arch: ArchSpec) -> list[str]:
    pr, ar = arch.precision_bytes, arch.area
    return [
        "A configuration is valid only if ALL of the following hold "
        "(TM=tm1*tm2, TN=tn1*tn2, TK=tk1*tk2, P=px*py):",
        "- TM divides M, TN divides N, TK divides K.",
        f"- px*py <= {arch.pe_max}.",
        f"- L1 register file: {pr.input}*tm1*tk1 + {pr.weight}*tk1*tn1 + {pr.output}*tm1*tn1"
        " <= b_l1 (bytes).",
        f"- L2 SRAM: ({pr.input}*TM*TK + {pr.weight}*TK*TN + {pr.output}*TM*TN) / 1024"
        " <= b_l2 (KB).",
        f"- Area: A = {ar.overhead_factor:g} * [P*{ar.pe_mm2:g} + P*(b_l1/1024)*"
        f"{ar.rf_mm2_per_kb_per_pe:g} + b_l2*{ar.sram_mm2_per_kb:g}] <= {ar.a_max_mm2:g} mm^2.",
        "An invalid configuration has no EDP.",
    ]


def _invalid_entry(index: int, step: Step, with_diagnosis: bool) -> list[str]:
    lines = [f"{index}. {step.proposal.cfg.to_json()} -> INVALID"]
    if with_diagnosis:
        lines += [f"   {render_diagnosis(d)}" for d in step.result.diagnostics]
    return lines


def build_prompt(
    space: DesignSpace,
    state: RunState,
    *,
    mode: Mode,
    with_diagnosis: bool,
    retry_feedback: str | None = None,
) -> str:
    if mode not in ("EXPLORE", "REPAIR"):
        raise ValueError(f"mode harus EXPLORE atau REPAIR, bukan {mode!r}")
    history = state.history
    last = history[-1] if history else None
    if mode == "REPAIR" and (last is None or last.result.valid):
        raise ValueError("mode REPAIR memerlukan langkah terakhir yang invalid")

    valid = sorted(
        (s for s in history if s.result.valid), key=lambda s: (s.result.edp or 0.0, s.iter)
    )[:TOP_VALID]
    invalid = [s for s in history if not s.result.valid][-RECENT_INVALID:]

    out: list[str] = [
        "You are helping to design a systolic-array accelerator for a GEMM workload. The goal is "
        "to find the configuration with the lowest energy-delay product (EDP = energy x latency).",
        "",
        "## Workload and design space",
        space.describe(),
        "",
        "## Validity constraints",
        *_constraints(space.arch),
        "",
        "## Evaluation history",
        f"Best valid configurations so far (lowest EDP first, at most {TOP_VALID}):",
    ]
    out += (
        [f"{i}. {s.proposal.cfg.to_json()} EDP={s.result.edp:.6g}" for i, s in enumerate(valid, 1)]
        if valid
        else ["(none yet)"]
    )
    out.append(f"Most recent invalid configurations (oldest first, at most {RECENT_INVALID}):")
    if invalid:
        for i, s in enumerate(invalid, 1):
            out += _invalid_entry(i, s, with_diagnosis)
    else:
        out.append("(none yet)")
    if with_diagnosis:
        out.append(
            f"{DIAGNOSIS_PREFIX} notes: each INVALID entry above is followed by one DIAGNOSIS line "
            "per violated constraint, giving the required and capacity values, "
            "excess_ratio = required / capacity - 1, the largest contributing tensor and a "
            "breakdown where available."
        )
    out.append("All configurations already evaluated (do not repeat any of them):")
    out += [f"- {s.proposal.cfg.to_json()}" for s in history] or ["(none yet)"]
    out += ["", "## Task"]
    if mode == "EXPLORE":
        out.append(
            "Propose ONE new configuration that is likely to be valid and to achieve a lower EDP "
            "than the best valid configuration so far. It must not be in the already-evaluated "
            "list above."
        )
    else:
        assert last is not None
        out.append(f"Your previous proposal (iteration {last.iter}) was INVALID:")
        out.append(last.proposal.cfg.to_json())
        if with_diagnosis:
            out += [render_diagnosis(d) for d in last.result.diagnostics]
        out.append(
            "Propose ONE new configuration that fixes the problem, is valid, and has a low EDP. "
            "It must be different from every already-evaluated configuration."
        )
    out += [
        "",
        "## Answer format",
        "Reply with a single JSON object and nothing else (no prose, no code fences), with "
        f"exactly these 11 keys: {', '.join(('tm1', 'tn1', 'tk1', 'tm2', 'tn2', 'tk2'))}, "
        "loop_order, px, py, b_l1, b_l2. Tile values, px, py, b_l1 and b_l2 must be integers; "
        "loop_order must be a string.",
    ]
    if retry_feedback is not None:
        out += [
            "",
            "## Correction needed",
            f"Your previous answer was rejected: {retry_feedback}",
            "Reply again with a single JSON object and nothing else.",
        ]
    return "\n".join(out)
