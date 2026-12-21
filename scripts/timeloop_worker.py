"""Worker Timeloop yang berjalan DI DALAM kontainer (Python 3.10). Milik Orang 1 (M4).

Hanya pustaka standar + ``pytimeloop`` (tidak mengimpor ``cfbo``, yang butuh Python >= 3.11).

Pemakaian (di kontainer)::

    python3 timeloop_worker.py <case_dir> [<case_dir> ...]

Tiap ``case_dir`` berisi ``arch.yaml``, ``map.yaml``, ``prob.yaml``. Worker menjalankan
``timeloop-model`` lewat ``pytimeloop.timeloopfe.v4`` ke ``<case_dir>/out`` lalu menulis
``<case_dir>/result.json``:

* ``status: "ok"`` + ``cycles``, ``utilization_pct``, ``computes``, ``cycle_seconds``,
  ``energy_j`` (per komponen, joule), ``area_m2`` (per komponen), ``wall_s``, ``stats_file``;
* ``status: "error"`` + ``error`` (traceback lengkap). Kegagalan TIDAK ditelan dan TIDAK
  dikelompokkan sebagai "mapping ditolak": pengelompokan itu baru boleh dibuat setelah pesan
  penolakan Timeloop yang sebenarnya teramati.

Exit code: 0 bila semua kasus ok, 1 bila ada yang error, 2 bila tanpa argumen.
Jumlah akses TIDAK dibaca di sini: ``OutputStats.accesses`` kosong pada image ini; sisi
host membaca ``out/timeloop-model.stats.txt`` dengan ``cfbo.evaluators.timeloop_stats``.
"""

from __future__ import annotations

import json
import shutil
import sys
import time
import traceback
from pathlib import Path

INPUTS = ("arch.yaml", "map.yaml", "prob.yaml")
PREFIX = "timeloop-model"  # prefix berkas keluaran teramati (tanpa titik) berfungsi
STATS_NAME = PREFIX + ".stats.txt"


def _load_tl():
    import pytimeloop.timeloopfe.v4 as tl

    return tl


def _run(case: Path, tl) -> dict:
    for name in INPUTS:
        if not (case / name).is_file():
            raise FileNotFoundError(f"berkas masukan tidak ada: {case / name}")
    out = case / "out"
    spec = tl.Specification.from_yaml_files(*(str(case / n) for n in INPUTS))
    t0 = time.perf_counter()
    tl.call_model(spec, output_dir=str(out))
    stats = tl.parse_timeloop_output(spec, str(out), PREFIX)
    wall = time.perf_counter() - t0
    if not (out / STATS_NAME).is_file():
        raise FileNotFoundError(f"{STATS_NAME} tidak terbentuk di {out}")
    return {
        "status": "ok",
        "cycles": int(stats.cycles),
        "utilization_pct": float(stats.percent_utilization),
        "computes": int(stats.computes),
        "cycle_seconds": float(stats.cycle_seconds),
        "energy_j": {k: float(v) for k, v in stats.per_component_energy.items()},
        "area_m2": {k: float(v) for k, v in stats.per_component_area.items()},
        "wall_s": wall,
        "stats_file": f"out/{STATS_NAME}",
    }


def run_case(case_dir: str, tl=None) -> dict:
    """Jalankan satu kasus; selalu menulis ``result.json`` (ok atau error)."""
    case = Path(case_dir)
    case.mkdir(parents=True, exist_ok=True)
    # Buang sisa lama supaya kegagalan tak tampak seperti hasil basi.
    (case / "result.json").unlink(missing_ok=True)
    shutil.rmtree(case / "out", ignore_errors=True)
    try:
        result = _run(case, tl if tl is not None else _load_tl())
    except Exception:  # noqa: BLE001 - dicatat utuh di result.json, bukan ditelan
        result = {"status": "error", "error": traceback.format_exc()}
    (case / "result.json").write_text(json.dumps(result, indent=2))
    return result


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    code = 0
    try:
        tl = _load_tl()
    except Exception:  # noqa: BLE001
        tl = None  # run_case akan mencoba lagi dan mencatat galatnya per kasus
    for case in argv:
        res = run_case(case, tl=tl)
        if res["status"] == "ok":
            print(
                f"[ok] {case}: cycles={res['cycles']} util={res['utilization_pct']:.1f}% "
                f"wall={res['wall_s']:.2f}s"
            )
        else:
            print(f"[ERROR] {case}:\n{res['error']}")
            code = 1
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
