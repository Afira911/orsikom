"""Entry point `cfbo` (I/O). Milik Orang 2; subperintah diisi bertahap (M3, M5, M9, M10)."""

from __future__ import annotations

import sys
from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """Kerangka M0: belum ada subperintah. Gagal keras, bukan diam-diam."""
    args = list(sys.argv[1:] if argv is None else argv)
    sys.stderr.write(f"cfbo: subperintah belum diimplementasikan: {args}\n")
    return 2
