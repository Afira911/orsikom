"""Simulasi terjemahan akhir baris Windows agar tes akhir-baris bermakna juga di Linux/macOS.

Di Windows, berkas teks yang dibuka untuk ditulis dengan `newline=None` (bawaan) mengubah setiap
`\\n` menjadi `\\r\\n`. Fixture ini meniru perilaku itu pada `Path.open` (yang juga dipakai
`Path.write_text`), sehingga penulis yang lupa menetapkan `newline` menghasilkan CRLF di mana pun
tes dijalankan.
"""

from __future__ import annotations

import pathlib
from collections.abc import Iterator
from typing import Any

import pytest


@pytest.fixture
def windows_newlines(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    real_open = pathlib.Path.open

    def win_open(
        self: pathlib.Path,
        mode: str = "r",
        buffering: int = -1,
        encoding: str | None = None,
        errors: str | None = None,
        newline: str | None = None,
    ) -> Any:
        writing = any(m in mode for m in "wax+")
        if "b" not in mode and writing and newline is None:
            newline = "\r\n"  # perilaku bawaan Python di Windows
        return real_open(self, mode, buffering, encoding, errors, newline)

    monkeypatch.setattr(pathlib.Path, "open", win_open)
    yield


def assert_lf_only(*paths: pathlib.Path) -> None:
    for p in paths:
        assert p.exists(), p
        assert b"\r" not in p.read_bytes(), f"{p.name} mengandung CR (akhir baris CRLF)"
