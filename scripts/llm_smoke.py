"""Smoke test satu panggilan Gemini; logika ada di `cfbo.llm.smoke`.

Pakai: set variabel lingkungan GEMINI_API_KEY, lalu `python scripts/llm_smoke.py`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cfbo.llm.smoke import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
