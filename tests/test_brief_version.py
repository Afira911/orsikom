"""`cfbo.BRIEF_VERSION` harus sama dengan versi di brief (judul dan baris terakhir §10).

Konstanta ini masuk meta.json setiap run (`brief_version`), jadi tertinggal berarti hasil
mencatat versi brief yang salah. Tes ini gagal bila brief dinaikkan tanpa menaikkan konstanta.
"""

from __future__ import annotations

import re
from pathlib import Path

import cfbo
from cfbo import store

REPO = Path(__file__).resolve().parents[1]
BRIEF = REPO / "BRIEF_CF-LLM-BO.md"


def test_store_uses_the_single_constant() -> None:
    assert store.BRIEF_VERSION is cfbo.BRIEF_VERSION


def test_constant_matches_brief_title() -> None:
    first = BRIEF.read_text(encoding="utf-8").splitlines()[0]
    match = re.search(r"BRIEF CF-LLM-BO v(\d+\.\d+)\b", first)
    assert match, f"judul brief tidak dikenali: {first!r}"
    assert match.group(1) == cfbo.BRIEF_VERSION


def test_constant_matches_last_version_row_of_section_10() -> None:
    rows = re.findall(r"^\| (\d+\.\d+) \|", BRIEF.read_text(encoding="utf-8"), re.MULTILINE)
    assert rows, "tabel riwayat versi §10 tidak ditemukan"
    assert rows[-1] == cfbo.BRIEF_VERSION
