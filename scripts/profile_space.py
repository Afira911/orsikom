"""Profil ruang desain: 40.000 sampel acak per workload (brief §8 M3).

Pemakaian:
    python scripts/profile_space.py [--n 40000] [--seed 12345] [--out profile.json]
                                    [--arch configs/arch.yaml] [--workloads-dir configs/workloads]

Mencetak VMR, frekuensi tiap kode pelanggaran, porsi bound compute/SRAM/DRAM, rentang
log10(EDP), dan perbandingan dengan brief §5. Deviasi >2 poin persen dilaporkan (exit code
tetap 0: ini laporan, bukan gerbang); koefisien TIDAK disetel.
Skrip ini melakukan I/O (membaca YAML, menulis JSON opsional); logikanya ada di
cfbo.analysis.profile.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from cfbo.analysis.profile import deviations_from_brief, format_profile, profile_workload
from cfbo.contracts import ArchSpec, Workload

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKLOAD_FILES = ("resnet50_conv3x.yaml", "bert_ffn.yaml")


def _load(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=40_000, help="sampel per workload")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--arch", type=Path, default=REPO_ROOT / "configs" / "arch.yaml")
    ap.add_argument("--workloads-dir", type=Path, default=REPO_ROOT / "configs" / "workloads")
    ap.add_argument("--out", type=Path, default=None, help="tulis hasil sebagai JSON")
    args = ap.parse_args(argv)

    arch = ArchSpec.model_validate(_load(args.arch))
    profiles = []
    for fname in WORKLOAD_FILES:
        workload = Workload.model_validate(_load(args.workloads_dir / fname))
        profile = profile_workload(workload, arch, n=args.n, seed=args.seed)
        profile["deviations_from_brief"] = deviations_from_brief(profile)
        profiles.append(profile)
        print(format_profile(profile))
        if profile["deviations_from_brief"]:
            print("  !! DEVIASI dari brief §5 (>2 poin persen):")
            for note in profile["deviations_from_brief"]:
                print(f"     - {note}")
        else:
            print("  Sesuai brief §5 (selisih <= 2 poin persen).")
        print()
    if args.out is not None:
        args.out.write_text(json.dumps(profiles, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Ditulis: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
