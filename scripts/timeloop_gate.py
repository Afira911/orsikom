"""Gerbang Timeloop (brief §5, M4): jalankan kriteria 2-5 dan cetak putusan backend.

Dijalankan di HOST (Python >= 3.11) dengan kontainer Timeloop hidup dan folder kerja bersama.

Prasyarat (sekali):
    - salin scripts/timeloop_worker.py ke folder bersama (path kontainernya: CONTAINER_DIR)
    - set variabel lingkungan:
        CFBO_TIMELOOP_CONTAINER      nama kontainer (docker ps)
        CFBO_TIMELOOP_HOST_DIR       folder bersama di host
        CFBO_TIMELOOP_CONTAINER_DIR  path folder yang sama di kontainer
        CFBO_TIMELOOP_IMAGE_TAG      tag image (untuk nama backend timeloop@<tag>)

Pemakaian:
    python scripts/timeloop_gate.py --criterion-1 yes [--n 20] [--seed 2026] [--out gate_report.md]

`--criterion-1 yes` hanya bila contoh bawaan Docker sudah dijalankan dan benar; tanpa itu
putusan otomatis analytical_v2. Kandidat kriteria 2-4 acak valid per workload; kriteria 5
memakai config GEMM dengan semua hitungan loop DRAM dan L2 lebih dari 1 (ResNet, 8x8 PE).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cfbo.contracts import DesignConfig
from cfbo.evaluators.timeloop import TimeloopEvaluator, TimeloopRunError
from cfbo.evaluators.timeloop_gate import (
    check_criterion_2_3,
    check_criterion_4,
    check_criterion_5,
    pick_valid_candidates,
    render_report,
)
from cfbo.runner import load_arch, load_workload

WORKLOADS = ("resnet50_conv3x", "bert_ffn")
# Semua hitungan DRAM (7,4,4) dan L2 (2,2,144) > 1 pada ResNet; valid menurut ConstraintChecker.
CRITERION_5_BASE = DesignConfig(
    tm1=7, tn1=2, tk1=2, tm2=16, tn2=16, tk2=144,
    loop_order="MNK", px=8, py=8, b_l1=128, b_l2=64,
)  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--criterion-1", choices=["yes", "no"], required=True)
    ap.add_argument("--n", type=int, default=20, help="kandidat valid per workload")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--configs-dir", type=Path, default=Path("configs"))
    ap.add_argument("--out", type=Path, default=Path("gate_report.md"))
    args = ap.parse_args(argv)

    arch = load_arch(args.configs_dir / "arch.yaml")
    evaluators, cands = {}, {}
    try:
        for wid in WORKLOADS:
            w = load_workload(args.configs_dir, wid)
            evaluators[wid] = TimeloopEvaluator(w, arch)
            cands[wid] = pick_valid_candidates(w, arch, args.n, args.seed)
        c2, c3 = check_criterion_2_3(evaluators, cands)
        first = evaluators[WORKLOADS[0]]
        c4 = check_criterion_4(first, cands[WORKLOADS[0]][:3])
        c5 = check_criterion_5(first, CRITERION_5_BASE)
    except TimeloopRunError as exc:
        print(f"GAGAL (infrastruktur): {exc}", file=sys.stderr)
        return 2

    report = render_report([c2, c3, c4, c5], criterion_1_ok=args.criterion_1 == "yes")
    args.out.write_text(report + "\n", encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
