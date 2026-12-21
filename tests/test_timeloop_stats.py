"""Tes M4: parser `timeloop-model.stats.txt` (stats ASLI dari 3 kasus smoke di Timeloop)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from cfbo.evaluators.timeloop_stats import TimeloopStatsError, parse_stats

FIX = Path(__file__).parent / "fixtures" / "timeloop_smoke"
SUMMARY = (FIX / "summary.txt").read_text()


def _summary(case: str) -> dict[str, int]:
    """Jumlah akses per level seperti dicetak summarize.py (jawaban yang diketahui)."""
    line = next(ln for ln in SUMMARY.splitlines() if ln.startswith(case + ":"))
    acc = re.search(r"acc=(\{.*\})", line)
    assert acc is not None
    return eval(acc.group(1))  # noqa: S307 - berkas tes sendiri


def _stats(case: str):
    return parse_stats((FIX / case / "stats.txt").read_text())


@pytest.mark.parametrize("case", ["case_00_opt", "case_mix_MNK", "case_mix_KMN"])
def test_level_access_totals_match_summary(case: str) -> None:
    s = _stats(case)
    want = _summary(case)
    for level in ("RegisterFile", "GlobalBuffer", "MainMemory"):
        assert s.levels[level].accesses == want[level], level


def test_header_numbers() -> None:
    s = _stats("case_mix_MNK")
    assert s.cycles == 1806336
    assert s.computes == 115605504
    assert s.utilization_pct == pytest.approx(100.0)
    assert s.energy_uj == pytest.approx(883.71, abs=0.01)  # baris "Energy: 883.71 uJ"
    assert _stats("case_00_opt").utilization_pct == pytest.approx(87.5)


def test_per_tensor_accesses_mnk() -> None:
    gb = _stats("case_mix_MNK").levels["GlobalBuffer"]
    # nilai dibaca langsung dari stats.txt: reads + fills + updates, kali instans
    assert gb.tensors["Weights"].accesses == 3096576
    assert gb.tensors["Inputs"].accesses == 10838016
    assert gb.tensors["Outputs"].accesses == 702464
    dram = _stats("case_mix_MNK").levels["MainMemory"]
    assert dram.tensors["Outputs"].accesses == 100352
    assert dram.tensors["Outputs"].energy_pj == pytest.approx(100352 * 64.0)


def test_tensor_energy_uses_total_not_temporal_reduction_line() -> None:
    """'Temporal Reduction Energy (total)' (0,00) tidak boleh menimpa 'Energy (total)'."""
    out = _stats("case_mix_KMN").levels["GlobalBuffer"].tensors["Outputs"]
    assert out.energy_pj == pytest.approx(115806208 * 2.25, rel=0.01)  # 2,25 pJ dibulatkan


def test_levels_are_storage_levels_only_and_unique() -> None:
    """Hanya level penyimpanan bertensor; bagian 'Summary Stats' tidak menambah level."""
    s = _stats("case_mix_MNK")
    assert list(s.levels) == ["RegisterFile", "GlobalBuffer", "MainMemory"]
    assert s.levels["RegisterFile"].tensors.keys() == {"Weights", "Inputs", "Outputs"}


def test_garbage_text_fails_loudly() -> None:
    with pytest.raises(TimeloopStatsError):
        parse_stats("bukan keluaran timeloop")


def test_missing_tensor_block_fails_loudly() -> None:
    text = (FIX / "case_mix_MNK" / "stats.txt").read_text()
    broken = text.replace("    Outputs:\n", "    Gone:\n")
    with pytest.raises(TimeloopStatsError):
        parse_stats(broken)
