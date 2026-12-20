"""Entry point `cfbo` (I/O). Milik Orang 2.

Subperintah:
- `sanity`, `pilot`, `full`: jalankan grid eksperimen dari YAML (`--config`, `--resume`).
  `pilot` dan `full` menolak `llm.provider: scripted` (brief §6).
- `aggregate`, `analyze` (M9) dan `ref-optimum` (M3) milik Orang 1; sampai diimplementasikan
  mereka gagal keras dengan exit 2 (bukan diam-diam tidak melakukan apa-apa).

Kode keluar: 0 sukses · 1 ada run yang `aborted` (lanjutkan dengan `--resume`) · 2 kesalahan
penggunaan/konfigurasi, tidak ada run yang dimulai (atau run yang ada ditolak).
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from cfbo import BRIEF_VERSION
from cfbo.contracts import ArchSpec, Evaluator, Workload
from cfbo.runner import (
    ConfigError,
    GitInfo,
    RunnerError,
    RunSpec,
    build_optimizer,
    collect_git_info,
    load_arch,
    load_experiment,
    load_workload,
    run_dir_for,
    run_one,
    specs_for,
    unimplemented_methods,
)
from cfbo.space import DesignSpace
from cfbo.store import RunStore

EvaluatorFactory = Callable[[str, Workload, ArchSpec], Evaluator]

RUN_COMMANDS = ("sanity", "pilot", "full")
OTHER_OWNERS = {"aggregate": "M9, Orang 1", "analyze": "M9, Orang 1", "ref-optimum": "M3, Orang 1"}


def default_evaluator_factory(backend: str, workload: Workload, arch: ArchSpec) -> Evaluator:
    """Evaluator untuk `backend`. Gagal keras bila modulnya belum ada; tanpa adapter palsu.

    Asumsi antarmuka (milik Orang 1, M3/M4): kelas `AnalyticalEvaluator(workload, arch)` di
    `cfbo.evaluators.analytical` dan `TimeloopEvaluator(workload, arch)` di
    `cfbo.evaluators.timeloop`. Sesuaikan di sini bila konstruktornya berbeda.
    """
    if backend == "analytical_v2":
        try:
            from cfbo.evaluators.analytical import AnalyticalEvaluator
        except ImportError as exc:
            raise RuntimeError("backend analytical_v2 belum tersedia (M3 belum di-merge)") from exc
        return AnalyticalEvaluator(workload, arch)  # type: ignore[no-any-return]
    if backend == "timeloop":
        try:
            from cfbo.evaluators.timeloop import TimeloopEvaluator
        except ImportError as exc:
            raise RuntimeError("backend timeloop belum tersedia (M4 belum selesai)") from exc
        return TimeloopEvaluator(workload, arch)  # type: ignore[no-any-return]
    raise RuntimeError(f"backend tidak dikenal: {backend!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cfbo",
        description=f"CF-LLM-BO: eksperimen tiling dan hierarki memori (brief v{BRIEF_VERSION})",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for name in RUN_COMMANDS:
        p = sub.add_parser(name, help=f"jalankan eksperimen {name}")
        p.add_argument("--config", type=Path, required=True, help="YAML eksperimen")
        p.add_argument("--resume", action="store_true", help="lanjutkan run yang ada")
        p.add_argument("--results-dir", type=Path, default=Path("results"))
        p.add_argument("--configs-dir", type=Path, default=Path("configs"))
    for name, owner in OTHER_OWNERS.items():
        p = sub.add_parser(name, help=f"belum diimplementasikan ({owner})")
        p.add_argument("rest", nargs=argparse.REMAINDER)
    return parser


def _err(message: str) -> int:
    sys.stderr.write(f"cfbo: {message}\n")
    return 2


def _run_experiment(args: argparse.Namespace, factory: EvaluatorFactory) -> int:
    # Semua pemeriksaan di bawah terjadi sebelum ada berkas hasil yang dibuat.
    try:
        exp = load_experiment(args.config)
    except ConfigError as exc:
        return _err(str(exc))
    if args.command in ("pilot", "full") and exp.llm.provider == "scripted":
        return _err(f"provider 'scripted' ditolak di {args.command} (brief §6); pakai 'gemini'")
    missing = unimplemented_methods(exp.methods)
    if missing:
        return _err(f"metode belum diimplementasikan: {', '.join(missing)}")
    try:
        arch = load_arch(args.configs_dir / "arch.yaml")
        workloads = {w: load_workload(args.configs_dir, w) for w in exp.workloads}
    except ConfigError as exc:
        return _err(str(exc))

    specs = specs_for(exp, workloads, arch)
    if not args.resume:
        existing = [s.run_id for s in specs if RunStore(run_dir_for(args.results_dir, s)).exists()]
        if existing:
            shown = ", ".join(existing[:3]) + (" …" if len(existing) > 3 else "")
            return _err(f"{len(existing)} run sudah ada ({shown}); gunakan --resume")
    try:
        evaluators = {w: factory(exp.backend, wl, arch) for w, wl in workloads.items()}
    except Exception as exc:
        return _err(f"backend {exp.backend}: {exc}")
    return _run_grid(specs, evaluators, args, collect_git_info())


def _run_grid(
    specs: Sequence[RunSpec],
    evaluators: dict[str, Evaluator],
    args: argparse.Namespace,
    git: GitInfo,
) -> int:
    for spec in specs:
        space = DesignSpace(spec.workload, spec.arch)
        try:
            outcome = run_one(
                spec,
                optimizer=build_optimizer(spec, space),
                evaluator=evaluators[spec.workload.id],
                results_dir=args.results_dir,
                resume=args.resume,
                git=git,
            )
        except RunnerError as exc:
            return _err(str(exc))
        except Exception as exc:  # run_one sudah menandai aborted di meta.json
            sys.stderr.write(
                f"cfbo: run {spec.run_id} aborted: {type(exc).__name__}: {exc}\n"
                "cfbo: lanjutkan dengan --resume setelah masalahnya diperbaiki\n"
            )
            return 1
        note = f" (dilanjutkan dari {outcome.resumed_from})" if outcome.resumed_from else ""
        sys.stdout.write(f"{outcome.run_id}: {outcome.status}, {outcome.n_evals} evaluasi{note}\n")
    return 0


def main(
    argv: Sequence[str] | None = None, *, evaluator_factory: EvaluatorFactory | None = None
) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.command in OTHER_OWNERS:
        owner = OTHER_OWNERS[args.command]
        return _err(f"subperintah '{args.command}' belum diimplementasikan ({owner})")
    factory = evaluator_factory if evaluator_factory is not None else default_evaluator_factory
    return _run_experiment(args, factory)


if __name__ == "__main__":
    raise SystemExit(main())
