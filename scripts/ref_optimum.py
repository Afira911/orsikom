"""Optimum referensi analytical_v2: pencarian menyeluruh tervektorisasi (brief §8 M3).

Pemakaian:
    python scripts/ref_optimum.py [--out results/reference_optimum.json]
                                  [--n-verify 1000] [--chunk-size 1048576]

Untuk tiap workload: mencari EDP minimum atas SELURUH ruang desain valid, melaporkan
optimum lewat evaluator utama, lalu memverifikasi (kernel vektor vs evaluator skalar pada
n-verify config acak, galat relatif < 1e-9; tak ada config acak yang mengalahkan optimum).
Gagal keras (exit 1) bila verifikasi gagal; berkas keluaran tidak ditulis dalam kasus itu.

Skrip ini melakukan I/O; logika ada di cfbo.evaluators.reference. Pintu masuk
`cfbo ref-optimum` (cli.py, milik Orang 2) akan memanggil fungsi yang sama.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from cfbo.contracts import ArchSpec, Workload
from cfbo.evaluators.reference import (
    find_optimum,
    optimum_record,
    verify_optimum,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKLOAD_FILES = ("resnet50_conv3x.yaml", "bert_ffn.yaml")


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--arch", type=Path, default=REPO_ROOT / "configs" / "arch.yaml")
    ap.add_argument("--workloads-dir", type=Path, default=REPO_ROOT / "configs" / "workloads")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "reference_optimum.json")
    ap.add_argument("--n-verify", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0, help="seed sampel verifikasi")
    ap.add_argument("--chunk-size", type=int, default=1 << 20)
    args = ap.parse_args(argv)

    arch = ArchSpec.model_validate(_load(args.arch))
    records = []
    for fname in WORKLOAD_FILES:
        w = Workload.model_validate(_load(args.workloads_dir / fname))
        print(f"== {w.id}: pencarian menyeluruh ...", flush=True)
        res = find_optimum(w, arch, chunk_size=args.chunk_size, progress=None)
        rep = verify_optimum(w, arch, res, n_random=args.n_verify, seed=args.seed)
        rec = optimum_record(res, w, arch, rep)
        records.append(rec)
        c = res.config
        print(f"   ukuran ruang      : {res.size:,}")
        print(f"   valid (eksak)     : {res.n_valid:,}  (VMR {res.n_valid / res.size:.4f})")
        print(f"   EDP optimum       : {res.edp:.6g} µJ·cycle  (log10 {rec['log10_edp']:.4f})")
        print(f"   energi / latensi  : {res.energy_uj:.6g} µJ / {res.latency_cycles:.6g} cycle")
        print(f"   area              : {res.area_mm2:.4f} mm2")
        print(f"   titik pada optimum: {res.n_at_optimum}")
        print(f"   config            : {c.to_json()}")
        print(f"   waktu             : {res.wall_time_s:.1f} s   label: {res.label}")
        print(
            f"   verifikasi        : ok={rep.ok}  optimum_vs_vektor={rep.optimum_rel_error:.2e}  "
            f"vektor_vs_skalar_maks={rep.vector_vs_scalar_max_rel_error:.2e}  "
            f"acak_lebih_baik={rep.n_sampled_better_than_optimum}/{rep.n_sampled_valid}",
            flush=True,
        )
        if not rep.ok:
            print("GAGAL verifikasi; berkas tidak ditulis.", file=sys.stderr)
            return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Ditulis: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
