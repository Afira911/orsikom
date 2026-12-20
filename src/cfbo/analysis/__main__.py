"""`python -m cfbo.analysis {aggregate|analyze}`: entri analisis (M9). Milik Orang 1.

`cli.py` (Orang 2) masih menolak `cfbo aggregate`/`cfbo analyze`; modul ini membuat keduanya
dapat dipakai sekarang tanpa menyentuh `cli.py`. Penyambungan ke `cfbo` cukup memanggil `main`.

Kode keluar (sama dengan cli.py): 0 sukses · 1 data tak lolos pemeriksaan · 2 salah pemakaian atau
masukan tidak ada.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from cfbo.analysis.aggregate import (
    AggregateError,
    AnalysisInputError,
    aggregate,
    analyze_experiment,
    expected_run_ids,
    write_all_evals,
)
from cfbo.analysis.metrics import MetricsError
from cfbo.analysis.stats import StatsError
from cfbo.runner import ConfigError, load_experiment
from cfbo.store import StoreError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cfbo.analysis")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("aggregate", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--exp-id", required=True)
        p.add_argument("--results-dir", type=Path, default=Path("results"))
        p.add_argument("--config", type=Path, help="YAML eksperimen: periksa grid run lengkap")
    sub.choices["aggregate"].add_argument("--strict", action="store_true")
    a = sub.choices["analyze"]
    a.add_argument("--lenient", action="store_true", help="jangan strict (lewati run bermasalah)")
    a.add_argument(
        "--reference", type=Path, help="reference_optimum.json (default: <results-dir>/ bila ada)"
    )
    return parser


def _err(msg: str, code: int) -> int:
    sys.stderr.write(f"cfbo-analysis: {msg}\n")
    return code


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    expected = None
    if args.config is not None:
        try:
            exp = load_experiment(args.config)
        except ConfigError as exc:
            return _err(str(exc), 2)
        if exp.exp_id != args.exp_id:
            return _err(f"--exp-id {args.exp_id!r} != exp_id di config ({exp.exp_id!r})", 2)
        expected = expected_run_ids(exp)
    try:
        if args.command == "aggregate":
            res = aggregate(args.results_dir, args.exp_id, strict=args.strict, expected=expected)
            out = write_all_evals(res, args.results_dir / args.exp_id / "all_evals.csv")
            for line in (*res.issues, *res.warnings):
                sys.stderr.write(f"cfbo-analysis: {line}\n")
            sys.stdout.write(f"{len(res.runs)} run, {len(res.evals)} evaluasi → {out}\n")
            return 0
        reference = args.reference
        if reference is None:
            default = args.results_dir / "reference_optimum.json"
            reference = default if default.is_file() else None
        done = analyze_experiment(
            args.results_dir, args.exp_id, strict=not args.lenient, expected=expected,
            reference_path=reference,
        )  # fmt: skip
        for line in done.warnings:
            sys.stderr.write(f"cfbo-analysis: {line}\n")
        sys.stdout.write(f"{done.n_runs} run, {done.n_evals} evaluasi; ditulis:\n")
        for p in done.outputs:
            sys.stdout.write(f"  {p}\n")
        return 0
    except AnalysisInputError as exc:
        return _err(str(exc), 2)
    except (AggregateError, StoreError, MetricsError, StatsError) as exc:
        return _err(str(exc), 1)


if __name__ == "__main__":
    raise SystemExit(main())
