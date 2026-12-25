"""Runner satu run + konfigurasi eksperimen (brief §6-§8). I/O. Milik Orang 2.

`run_one` menjalankan satu run (satu metode, workload, seed) sampai anggaran habis:
- anggaran persis `spec.budget` evaluasi (valid maupun invalid memakai 1 anggaran);
- RNG per iterasi diturunkan optimizer dari (seed, method_idx, iter) (lihat optimizers/base.py);
- tiap evaluasi langsung ditulis ke evals.csv (flush+fsync), lalu meta.json diperbarui;
- `resume` membangun ulang `RunState` dari evals.csv dan menolak bila hash konfigurasi di
  meta.json berbeda;
- pengecualian apa pun menandai run `aborted` di meta.json lalu dilempar ulang (tidak ditelan).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from cfbo import BRIEF_VERSION
from cfbo.contracts import ArchSpec, Evaluator, LLMClient, Optimizer, RunState, Workload
from cfbo.optimizers.base import METHOD_IDS
from cfbo.optimizers.gp_bo import VanillaGPBO
from cfbo.optimizers.llm_methods import USES_DIAGNOSIS, build_llm_method
from cfbo.optimizers.random_search import RandomSearch
from cfbo.space import DesignSpace
from cfbo.store import (
    RunStore,
    StoreError,
    format_eval_row,
    parse_eval_row,
)

MethodName = Literal["random", "vanilla_gp_bo", "llm_only", "llm_bo_nofb", "cf_llm_bo"]
Backend = Literal["analytical_v2", "timeloop"]
Provider = Literal["gemini", "scripted"]
ThinkingLevel = Literal["LOW", "MEDIUM", "HIGH", "XHIGH"]

_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_WORKLOAD_ID_RE = re.compile(r"[A-Za-z0-9_-]+")
_LIBRARIES = ("numpy", "scipy", "scikit-learn", "pandas", "pydantic", "pyyaml", "google-genai")


class RunnerError(Exception):
    """Run tidak dapat dimulai/dilanjutkan (bukan kegagalan di tengah run)."""


class RunExistsError(RunnerError):
    """Direktori run sudah berisi berkas dan `resume` tidak diminta."""


class ResumeError(RunnerError):
    """Run tidak dapat dilanjutkan: meta/evals hilang, tak konsisten, atau hash berbeda."""


class ConfigError(ValueError):
    """Berkas konfigurasi (YAML) tidak dapat dibaca atau tidak sesuai skema."""


# --------------------------------------------------------------------------- pengaturan
class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LlmSettings(_Frozen):
    provider: Provider
    model: str = Field(min_length=1)
    temperature: float = Field(ge=0)
    thinking_level: ThinkingLevel


class GpSettings(_Frozen):
    pool_size: int = Field(gt=0)
    ei_xi: float = Field(ge=0)
    penalty_lambda: float = Field(gt=0)


class RunSpec(_Frozen):
    """Semua yang menentukan hasil satu run. `spec_hash()` masuk meta.json dan dicek saat resume."""

    exp_id: str
    method: MethodName
    workload: Workload
    arch: ArchSpec
    seed: int
    budget: int = Field(gt=0)
    backend: str = Field(min_length=1)
    n_llm: int | None = Field(default=None, ge=0)
    vanilla_n_init: int | None = Field(default=None, ge=1)
    llm: LlmSettings | None = None
    gp: GpSettings | None = None

    @field_validator("exp_id")
    @classmethod
    def _safe_exp_id(cls, v: str) -> str:
        if not _ID_RE.fullmatch(v):
            raise ValueError(f"exp_id tidak aman sebagai nama folder: {v!r}")
        return v

    @property
    def run_id(self) -> str:
        return f"{self.exp_id}/{self.workload.id}/{self.method}/seed_{self.seed}"

    def spec_hash(self) -> str:
        canon = json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canon.encode("utf-8")).hexdigest()


def run_dir_for(results_dir: Path | str, spec: RunSpec) -> Path:
    return Path(results_dir) / spec.exp_id / spec.workload.id / spec.method / f"seed_{spec.seed}"


# --------------------------------------------------------------------------- optimizer
def _build_random(spec: RunSpec, space: DesignSpace) -> Optimizer:
    return RandomSearch(space, spec.seed, METHOD_IDS["random"])


def _build_vanilla(spec: RunSpec, space: DesignSpace) -> Optimizer:
    if spec.gp is None:
        raise ValueError(
            "vanilla_gp_bo memerlukan pengaturan gp (pool_size, ei_xi, penalty_lambda)"
        )
    if spec.vanilla_n_init is None:
        raise ValueError("vanilla_gp_bo memerlukan vanilla_n_init")
    return VanillaGPBO(
        space,
        spec.seed,
        n_init=spec.vanilla_n_init,
        pool_size=spec.gp.pool_size,
        ei_xi=spec.gp.ei_xi,
        penalty_lambda=spec.gp.penalty_lambda,
    )


_FACTORIES: dict[str, Callable[[RunSpec, DesignSpace], Optimizer]] = {
    "random": _build_random,
    "vanilla_gp_bo": _build_vanilla,
}


def _build_llm(spec: RunSpec, space: DesignSpace, client: LLMClient | None) -> Optimizer:
    if spec.llm is None or spec.n_llm is None:
        raise ValueError(f"{spec.method} memerlukan pengaturan llm dan n_llm")
    if client is None:
        raise ValueError(f"{spec.method} memerlukan klien LLM")
    gp = spec.gp
    return build_llm_method(
        spec.method,
        space,
        client,
        run_id=spec.run_id,
        seed=spec.seed,
        temperature=spec.llm.temperature,
        n_llm=spec.n_llm,
        budget=spec.budget,
        gp_settings=None if gp is None else (gp.pool_size, gp.ei_xi, gp.penalty_lambda),
    )


def build_optimizer(
    spec: RunSpec, space: DesignSpace, client: LLMClient | None = None
) -> Optimizer:
    """Optimizer untuk `spec.method`; metode LLM memerlukan `client`."""
    if spec.method in USES_DIAGNOSIS:
        return _build_llm(spec, space, client)
    return _FACTORIES[spec.method](spec, space)


# ----------------------------------------------------------------------- konfigurasi
def _unique(values: list[Any], what: str) -> list[Any]:
    if len(set(values)) != len(values):
        raise ValueError(f"{what} tidak boleh berisi duplikat")
    return values


class ExperimentConfig(_Frozen):
    """YAML eksperimen (§7). Semua kunci wajib; kunci tak dikenal ditolak."""

    exp_id: str
    backend: Backend
    methods: list[MethodName] = Field(min_length=1)
    workloads: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    budget: int = Field(gt=0)
    n_llm: int = Field(ge=0)
    vanilla_n_init: int = Field(ge=1)
    llm: LlmSettings
    gp: GpSettings

    @field_validator("exp_id")
    @classmethod
    def _safe_exp_id(cls, v: str) -> str:
        if not _ID_RE.fullmatch(v):
            raise ValueError(f"exp_id tidak aman sebagai nama folder: {v!r}")
        return v

    @field_validator("methods", "workloads", "seeds")
    @classmethod
    def _no_duplicates(cls, v: list[Any]) -> list[Any]:
        return _unique(v, "daftar")

    @field_validator("workloads")
    @classmethod
    def _workload_ids(cls, v: list[str]) -> list[str]:
        for w in v:
            if not _WORKLOAD_ID_RE.fullmatch(w):
                raise ValueError(f"id workload tidak valid: {w!r}")
        return v

    @model_validator(mode="after")
    def _within_budget(self) -> Self:
        if self.n_llm > self.budget:
            raise ValueError(f"n_llm {self.n_llm} > budget {self.budget}")
        if self.vanilla_n_init > self.budget:
            raise ValueError(f"vanilla_n_init {self.vanilla_n_init} > budget {self.budget}")
        return self


def _load_yaml(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except OSError as exc:
        raise ConfigError(f"tidak dapat membaca {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML rusak di {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: isi harus berupa pemetaan (kunci: nilai)")
    return data


def load_experiment(path: Path | str) -> ExperimentConfig:
    path = Path(path)
    try:
        return ExperimentConfig.model_validate(_load_yaml(path))
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_arch(path: Path | str) -> ArchSpec:
    path = Path(path)
    try:
        return ArchSpec.model_validate(_load_yaml(path))
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc


def load_workload(configs_dir: Path | str, workload_id: str) -> Workload:
    """Muat `<configs_dir>/workloads/<id>.yaml`; `id` di berkas harus sama dengan nama berkas."""
    if not _WORKLOAD_ID_RE.fullmatch(workload_id):
        raise ConfigError(f"id workload tidak valid: {workload_id!r}")
    path = Path(configs_dir) / "workloads" / f"{workload_id}.yaml"
    try:
        workload = Workload.model_validate(_load_yaml(path))
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from exc
    if workload.id != workload_id:
        raise ConfigError(f"{path}: id {workload.id!r} != {workload_id!r}")
    return workload


def specs_for(
    exp: ExperimentConfig, workloads: dict[str, Workload], arch: ArchSpec
) -> list[RunSpec]:
    """Semua run eksperimen, urut workload → metode → seed.

    Pengaturan yang tidak relevan untuk suatu metode dikosongkan (None) agar meta.json jujur:
    random tanpa llm/gp; vanilla_gp_bo hanya gp + n_init; llm_only hanya llm (n_llm = budget,
    semua evaluasi dari LLM); llm_bo_nofb dan cf_llm_bo memakai llm, gp, dan n_llm.
    """
    specs: list[RunSpec] = []
    for wid in exp.workloads:
        for method in exp.methods:
            for seed in exp.seeds:
                uses_llm = method in ("llm_only", "llm_bo_nofb", "cf_llm_bo")
                uses_gp = method in ("vanilla_gp_bo", "llm_bo_nofb", "cf_llm_bo")
                if method == "llm_only":
                    n_llm: int | None = exp.budget
                elif method in ("llm_bo_nofb", "cf_llm_bo"):
                    n_llm = exp.n_llm
                else:
                    n_llm = None
                specs.append(
                    RunSpec(
                        exp_id=exp.exp_id,
                        method=method,
                        workload=workloads[wid],
                        arch=arch,
                        seed=seed,
                        budget=exp.budget,
                        backend=exp.backend,
                        n_llm=n_llm,
                        vanilla_n_init=exp.vanilla_n_init if method == "vanilla_gp_bo" else None,
                        llm=exp.llm if uses_llm else None,
                        gp=exp.gp if uses_gp else None,
                    )
                )
    return specs


# ----------------------------------------------------------------------------- meta
@dataclass(frozen=True)
class GitInfo:
    commit: str | None
    dirty: bool | None


def collect_git_info(repo_dir: Path | str | None = None) -> GitInfo:
    """Commit HEAD dan status kotor repo kode. Di luar repo git → (None, None), tercatat null."""
    cwd = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parent

    def git(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=cwd, capture_output=True, text=True, check=True, timeout=30
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return out.stdout

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain")
    if head is None or status is None:
        return GitInfo(None, None)
    return GitInfo(commit=head.strip(), dirty=bool(status.strip()))


def library_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {"python": platform.python_version()}
    for lib in _LIBRARIES:
        try:
            versions[lib] = importlib.metadata.version(lib)
        except importlib.metadata.PackageNotFoundError:
            versions[lib] = None
    return versions


def utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_meta(
    spec: RunSpec, evaluator: Evaluator, git: GitInfo | None, started: str
) -> dict[str, Any]:
    version = getattr(evaluator, "version", None)
    return {
        "brief_version": BRIEF_VERSION,
        "config_hash": spec.spec_hash(),
        "git_commit": git.commit if git else None,
        "git_dirty": git.dirty if git else None,
        "exp_id": spec.exp_id,
        "run_id": spec.run_id,
        "method": spec.method,
        "workload": spec.workload.id,
        "seed": spec.seed,
        "budget": spec.budget,
        "n_llm": spec.n_llm,
        "backend": spec.backend,
        "backend_version": str(version) if version is not None else None,
        "llm_model": spec.llm.model if spec.llm else None,
        "temperature": spec.llm.temperature if spec.llm else None,
        "thinking_level": spec.llm.thinking_level if spec.llm else None,
        "pool_size": spec.gp.pool_size if spec.gp else None,
        "penalty_lambda": spec.gp.penalty_lambda if spec.gp else None,
        "ei_xi": spec.gp.ei_xi if spec.gp else None,
        "library_versions": library_versions(),
        "started_utc": started,
        "finished_utc": None,
        "status": "running",
        "abort_reason": None,
        "fallback_count": 0,
        "convergence_warnings": 0,
        "n_evals_done": 0,
    }


def _progress(
    meta: dict[str, Any], state: RunState, n_done: int, warnings_total: int
) -> dict[str, Any]:
    """Meta dengan penghitung terbaru. `n_done` = baris yang sudah tertulis di evals.csv;
    `warnings_total` = ConvergenceWarning sampai iterasi terakhir yang sudah tertulis."""
    fallbacks = sum(
        1 for s in state.history[:n_done] if s.proposal.candidate_source == "fallback_random"
    )
    return {
        **meta,
        "n_evals_done": n_done,
        "fallback_count": fallbacks,
        "convergence_warnings": warnings_total,
    }


# ----------------------------------------------------------------------------- resume
def _load_for_resume(store: RunStore, spec: RunSpec) -> tuple[dict[str, Any], list[dict[str, str]]]:
    if not store.meta_path.exists():
        raise ResumeError(f"tidak bisa resume {spec.run_id}: meta.json tidak ada")
    try:
        meta = store.read_meta()
    except StoreError as exc:
        raise ResumeError(f"meta.json {spec.run_id} tidak valid: {exc}") from exc
    if meta["config_hash"] != spec.spec_hash():
        raise ResumeError(
            f"hash konfigurasi berbeda untuk {spec.run_id}: meta={meta['config_hash'][:12]}…, "
            f"sekarang={spec.spec_hash()[:12]}…; konfigurasi berubah sejak run dimulai"
        )
    try:
        rows = store.read_evals() if store.evals_path.exists() else []
    except StoreError as exc:
        raise ResumeError(f"evals.csv {spec.run_id} tidak konsisten: {exc}") from exc
    if len(rows) > spec.budget:
        raise ResumeError(f"evals.csv punya {len(rows)} baris, melebihi budget {spec.budget}")
    if meta["n_evals_done"] > len(rows):
        raise ResumeError(
            f"meta.n_evals_done={meta['n_evals_done']} lebih besar dari {len(rows)} baris di "
            "evals.csv; berkas hasil rusak"
        )
    return meta, rows


@dataclass(frozen=True)
class RunOutcome:
    run_id: str
    run_dir: Path
    status: str
    n_evals: int
    resumed_from: int  # jumlah evaluasi yang sudah ada saat run_one dimulai (0 = run baru)


def _reason(exc: BaseException) -> str:
    text = str(exc)
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


# ---------------------------------------------------------------------------- run_one
def run_one(
    spec: RunSpec,
    *,
    optimizer: Optimizer,
    evaluator: Evaluator,
    results_dir: Path | str,
    resume: bool = False,
    clock: Callable[[], float] = time.perf_counter,
    now: Callable[[], str] = utc_now,
    git: GitInfo | None = None,
) -> RunOutcome:
    """Jalankan satu run sampai `spec.budget` evaluasi tertulis (lihat docstring modul).

    `clock` dipanggil tepat dua kali per iterasi (sebelum propose, sesudah evaluate) untuk
    `wall_time_s`; `now` memberi stempel waktu UTC meta.json. Keduanya dapat disuntik untuk tes.
    """
    run_dir = run_dir_for(results_dir, spec)
    store = RunStore(run_dir)
    state = RunState()
    base_warnings = 0
    warnings_total = 0

    if store.exists():
        if not resume:
            raise RunExistsError(
                f"run {spec.run_id} sudah ada di {run_dir}; gunakan --resume untuk melanjutkan"
            )
        meta, rows = _load_for_resume(store, spec)
        for row in rows:
            proposal, result = parse_eval_row(row)
            state.add(proposal, result)
        n_done = len(rows)
        resumed_from = n_done
        if meta["status"] == "completed":  # validate_meta menjamin n_evals_done == budget
            return RunOutcome(spec.run_id, run_dir, "completed", n_done, resumed_from)
        store.ensure_files()
        base_warnings = warnings_total = meta["convergence_warnings"]
        meta = {**meta, "status": "running", "abort_reason": None, "finished_utc": None}
        store.write_meta(_progress(meta, state, n_done, warnings_total))
    else:
        meta = _new_meta(spec, evaluator, git, now())
        store.create(meta)
        n_done = 0
        resumed_from = 0

    bind_log = getattr(optimizer, "bind_log", None)
    if bind_log is not None:
        bind_log(store.append_llm_log)

    try:
        for it in range(n_done + 1, spec.budget + 1):
            t0 = clock()
            proposal = optimizer.propose(state, it)
            result = evaluator.evaluate(proposal.cfg)
            wall = clock() - t0
            step = state.add(proposal, result)  # menolak konfigurasi duplikat (ValueError)
            store.append_eval(
                format_eval_row(
                    run_id=spec.run_id,
                    method=spec.method,
                    workload=spec.workload.id,
                    seed=spec.seed,
                    step=step,
                    wall_time_s=wall,
                )
            )
            n_done = it
            # Hanya peringatan sampai iterasi yang sudah tertulis: iterasi yang gagal akan
            # diulang saat resume, sehingga tidak boleh terhitung dua kali.
            warnings_total = base_warnings + int(getattr(optimizer, "convergence_warnings", 0))
            meta = _progress(meta, state, n_done, warnings_total)
            store.write_meta(meta)
        meta = {**meta, "status": "completed", "finished_utc": now()}
        store.write_meta(meta)
    except BaseException as exc:
        try:
            aborted = _progress(meta, state, n_done, warnings_total)
            aborted = {
                **aborted,
                "status": "aborted",
                "abort_reason": _reason(exc),
                "finished_utc": now(),
            }
            store.write_meta(aborted)
        except Exception as meta_exc:
            exc.add_note(f"gagal menulis status aborted ke meta.json: {meta_exc!r}")
        raise
    return RunOutcome(spec.run_id, run_dir, "completed", n_done, resumed_from)
