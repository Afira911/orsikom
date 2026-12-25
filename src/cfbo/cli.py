"""Entry point `cfbo` (I/O). Milik Orang 2.

Subperintah:
- `sanity`, `pilot`, `full`: jalankan grid eksperimen dari YAML (`--config`, `--resume`).
  `pilot` dan `full` menolak `llm.provider: scripted` (brief §6).
- `ref-optimum` (M3): optimum referensi analytical_v2 lewat pencarian menyeluruh; logikanya murni
  di `cfbo.evaluators.reference` (Orang 1), modul ini hanya memuat konfigurasi, mencetak, dan
  menulis JSON. Berkas keluaran ditulis hanya bila semua workload lolos verifikasi.
- `aggregate`, `analyze` (M9) milik Orang 1; sampai diimplementasikan mereka gagal keras dengan
  exit 2 (bukan diam-diam tidak melakukan apa-apa).

Kode keluar: 0 sukses · 1 ada run yang `aborted` (lanjutkan dengan `--resume`) atau verifikasi
optimum gagal · 2 kesalahan penggunaan/konfigurasi, tidak ada run yang dimulai (atau run yang ada
ditolak).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from cfbo import BRIEF_VERSION
from cfbo.contracts import ArchSpec, Evaluator, LLMClient, Workload
from cfbo.evaluators.reference import find_optimum, optimum_record, verify_optimum
from cfbo.llm.client import (
    CachingClient,
    GeminiClient,
    LLMConfigError,
    ResponseCache,
    ScriptedSanityClient,
)
from cfbo.optimizers.llm_methods import USES_DIAGNOSIS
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
)
from cfbo.space import DesignSpace
from cfbo.store import RunStore

EvaluatorFactory = Callable[[str, Workload, ArchSpec], Evaluator]

RUN_COMMANDS = ("sanity", "pilot", "full")
OTHER_OWNERS = {"aggregate": "M9, Orang 1", "analyze": "M9, Orang 1"}
DEFAULT_REF_WORKLOADS = ("resnet50_conv3x", "bert_ffn")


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


def build_llm_client(spec: RunSpec, space: DesignSpace, run_dir: Path) -> LLMClient | None:
    """Klien LLM satu run (None untuk metode tanpa LLM); cache respons di `<run>/llm_cache/`."""
    if spec.method not in USES_DIAGNOSIS or spec.llm is None:
        return None
    if spec.llm.provider == "scripted":
        return ScriptedSanityClient(space)
    gemini = GeminiClient(spec.llm.model, thinking_level=spec.llm.thinking_level)
    return CachingClient(gemini, ResponseCache(run_dir / "llm_cache"))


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
    ref = sub.add_parser(
        "ref-optimum", help="optimum referensi analytical_v2 (pencarian menyeluruh)"
    )
    ref.add_argument("--configs-dir", type=Path, default=Path("configs"))
    ref.add_argument("--workloads", nargs="+", default=list(DEFAULT_REF_WORKLOADS))
    ref.add_argument("--out", type=Path, default=Path("results") / "reference_optimum.json")
    ref.add_argument(
        "--n-verify", type=int, default=1000, help="jumlah config acak untuk verifikasi"
    )
    ref.add_argument("--seed", type=int, default=0, help="seed sampel verifikasi")
    ref.add_argument("--chunk-size", type=int, default=1 << 20)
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
    if exp.llm.provider == "gemini" and any(m in USES_DIAGNOSIS for m in exp.methods):
        try:
            GeminiClient(exp.llm.model)  # gagal sebelum ada berkas bila kunci belum diatur
        except LLMConfigError as exc:
            return _err(str(exc))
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
                optimizer=build_optimizer(
                    spec,
                    space,
                    build_llm_client(spec, space, run_dir_for(args.results_dir, spec)),
                ),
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


def _ref_optimum(args: argparse.Namespace) -> int:
    try:
        arch = load_arch(args.configs_dir / "arch.yaml")
        workloads = [load_workload(args.configs_dir, w) for w in args.workloads]
    except ConfigError as exc:
        return _err(str(exc))
    records = []
    for w in workloads:
        sys.stdout.write(f"== {w.id}: pencarian menyeluruh ...\n")
        sys.stdout.flush()
        res = find_optimum(w, arch, chunk_size=args.chunk_size, progress=None)
        rep = verify_optimum(w, arch, res, n_random=args.n_verify, seed=args.seed)
        rec = optimum_record(res, w, arch, rep)
        records.append(rec)
        sys.stdout.write(
            f"   ukuran ruang      : {res.size:,}\n"
            f"   valid (eksak)     : {res.n_valid:,}  (VMR {res.n_valid / res.size:.4f})\n"
            f"   EDP optimum       : {res.edp:.6g} µJ·cycle  (log10 {rec['log10_edp']:.4f})\n"
            f"   energi / latensi  : {res.energy_uj:.6g} µJ / {res.latency_cycles:.6g} cycle\n"
            f"   area              : {res.area_mm2:.4f} mm2\n"
            f"   titik pada optimum: {res.n_at_optimum}\n"
            f"   config            : {res.config.to_json()}\n"
            f"   waktu             : {res.wall_time_s:.1f} s   label: {res.label}\n"
            f"   verifikasi        : ok={rep.ok}  optimum_vs_vektor={rep.optimum_rel_error:.2e}  "
            f"vektor_vs_skalar_maks={rep.vector_vs_scalar_max_rel_error:.2e}  "
            f"acak_lebih_baik={rep.n_sampled_better_than_optimum}/{rep.n_sampled_valid}\n"
        )
        if not rep.ok:
            sys.stderr.write(f"cfbo: GAGAL verifikasi optimum {w.id}; berkas tidak ditulis\n")
            return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(records, indent=2, ensure_ascii=False) + "\n"
    args.out.write_text(text, encoding="utf-8", newline="\n")  # LF di semua OS
    sys.stdout.write(f"Ditulis: {args.out}\n")
    return 0


def main(
    argv: Sequence[str] | None = None, *, evaluator_factory: EvaluatorFactory | None = None
) -> int:
    args = build_parser().parse_args(list(sys.argv[1:] if argv is None else argv))
    if args.command == "ref-optimum":
        return _ref_optimum(args)
    if args.command in OTHER_OWNERS:
        owner = OTHER_OWNERS[args.command]
        return _err(f"subperintah '{args.command}' belum diimplementasikan ({owner})")
    factory = evaluator_factory if evaluator_factory is not None else default_evaluator_factory
    return _run_experiment(args, factory)


if __name__ == "__main__":
    raise SystemExit(main())
