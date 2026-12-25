"""Penyimpanan per-run: evals.csv, llm_log.jsonl, meta.json (brief §7). Milik Orang 2.

Tata letak: `<results>/<exp_id>/<workload>/<method>/seed_<seed>/{evals.csv, llm_log.jsonl,
meta.json}`. Konversi antara objek kontrak dan baris CSV (`format_eval_row`, `parse_eval_row`)
dan validator skema (`validate_*`) tidak melakukan I/O; hanya `RunStore` yang menyentuh disk.

Konvensi penulisan nilai (brief: "nilai kosong = string kosong"):
- bool → `True`/`False`; float → `repr(float)` (round-trip persis); None → string kosong.
- `diagnostics_json` dan `error_codes` kosong (bukan `[]`) bila tidak ada pelanggaran.
- `llm_model`, `prompt_tokens`, `completion_tokens`, `llm_retries` diambil dari
  `Proposal.llm_meta` (kunci bernama sama); kosong bila tidak ada.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from cfbo import BRIEF_VERSION
from cfbo.contracts import (
    DesignConfig,
    Diagnostic,
    EvalResult,
    Proposal,
    Step,
    violation_severity,
)

EVAL_COLUMNS: tuple[str, ...] = (
    "run_id", "method", "workload", "seed", "iter", "stage", "candidate_source", "is_repair",
    "parent_iter", "config_json", "valid", "error_codes", "energy_uj", "latency_cycles",
    "area_mm2", "edp", "log10_edp", "violation_severity", "diagnostics_json",
    "surrogate_trained", "predicted_log_edp", "predicted_p_valid", "backend", "llm_model",
    "prompt_tokens", "completion_tokens", "llm_retries", "wall_time_s",
)  # fmt: skip

LLM_LOG_KEYS: tuple[str, ...] = (
    "run_id", "iter", "attempt", "mode", "prompt", "response_raw", "parse_status",
    "parsed_config", "model", "temperature", "prompt_tokens", "completion_tokens", "latency_s",
    "timestamp_utc", "prompt_sha256",
)  # fmt: skip

# Kunci meta.json menurut §7, ditambah `config_hash` (diperlukan M5: "tolak resume bila hash
# konfigurasi di meta berbeda"); "library versions" → `library_versions`.
META_KEYS: tuple[str, ...] = (
    "brief_version", "config_hash", "git_commit", "git_dirty", "exp_id", "run_id", "method",
    "workload", "seed", "budget", "n_llm", "backend", "backend_version", "llm_model",
    "temperature", "thinking_level", "pool_size", "penalty_lambda", "ei_xi", "library_versions",
    "started_utc",
    "finished_utc", "status", "abort_reason", "fallback_count", "convergence_warnings",
    "n_evals_done",
)  # fmt: skip

STAGES = ("init", "llm", "bo", "random")
CANDIDATE_SOURCES = ("random", "llm", "gp", "fallback_random")
STATUSES = ("running", "completed", "aborted")
PARSE_STATUSES = ("ok", "json_error", "out_of_domain", "duplicate", "api_error")
LLM_MODES = ("EXPLORE", "REPAIR")

_INT_RE = re.compile(r"-?\d+")
_SHA_RE = re.compile(r"[0-9a-f]{64}")
_DIAG_LIST = TypeAdapter(list[Diagnostic])


class StoreError(ValueError):
    """Berkas hasil tidak sesuai skema §7 atau operasi penyimpanan tidak diizinkan."""


# ------------------------------------------------------------------------ format baris
def _s(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def format_eval_row(
    *,
    run_id: str,
    method: str,
    workload: str,
    seed: int,
    step: Step,
    wall_time_s: float,
) -> dict[str, str]:
    """Satu langkah → satu baris evals.csv (semua nilai string, urutan kolom tetap)."""
    p, r = step.proposal, step.result
    llm = p.llm_meta or {}
    diag_json = (
        json.dumps([d.model_dump() for d in r.diagnostics], separators=(",", ":"))
        if r.diagnostics
        else ""
    )
    row = {
        "run_id": run_id,
        "method": method,
        "workload": workload,
        "seed": seed,
        "iter": step.iter,
        "stage": p.stage,
        "candidate_source": p.candidate_source,
        "is_repair": p.is_repair,
        "parent_iter": p.parent_iter,
        "config_json": p.cfg.to_json(),
        "valid": r.valid,
        "error_codes": "|".join(d.code for d in r.diagnostics),
        "energy_uj": r.energy_uj,
        "latency_cycles": r.latency_cycles,
        "area_mm2": r.area_mm2,
        "edp": r.edp,
        "log10_edp": math.log10(r.edp) if r.edp is not None else None,
        "violation_severity": r.violation_severity,
        "diagnostics_json": diag_json,
        "surrogate_trained": p.surrogate_trained,
        "predicted_log_edp": p.predicted_log_edp,
        "predicted_p_valid": p.predicted_p_valid,
        "backend": r.backend,
        "llm_model": llm.get("llm_model"),
        "prompt_tokens": llm.get("prompt_tokens"),
        "completion_tokens": llm.get("completion_tokens"),
        "llm_retries": llm.get("llm_retries"),
        "wall_time_s": wall_time_s,
    }
    return {c: _s(row[c]) for c in EVAL_COLUMNS}


def _opt_float(v: str) -> float | None:
    return float(v) if v != "" else None


def _opt_int(v: str) -> int | None:
    return int(v) if v != "" else None


def parse_eval_row(row: Mapping[str, str]) -> tuple[Proposal, EvalResult]:
    """Baris evals.csv → (Proposal, EvalResult) untuk membangun ulang RunState saat resume.

    `EvalResult.eval_time_s` tidak ada di CSV (hanya `wall_time_s`), jadi diisi 0.0.
    `Proposal.llm_meta` hanya dipulihkan dari empat kolom LLM (kunci `llm_model`, `prompt_tokens`,
    `completion_tokens`, `llm_retries`); isi lengkapnya ada di llm_log.jsonl.
    """
    try:
        llm_cols = {
            "llm_model": row["llm_model"] or None,
            "prompt_tokens": _opt_int(row["prompt_tokens"]),
            "completion_tokens": _opt_int(row["completion_tokens"]),
            "llm_retries": _opt_int(row["llm_retries"]),
        }
        llm_meta = llm_cols if any(v is not None for v in llm_cols.values()) else None
        proposal = Proposal(
            cfg=DesignConfig.from_json(row["config_json"]),
            stage=row["stage"],  # type: ignore[arg-type]
            candidate_source=row["candidate_source"],  # type: ignore[arg-type]
            is_repair=row["is_repair"] == "True",
            parent_iter=_opt_int(row["parent_iter"]),
            predicted_log_edp=_opt_float(row["predicted_log_edp"]),
            predicted_p_valid=_opt_float(row["predicted_p_valid"]),
            surrogate_trained=row["surrogate_trained"] == "True",
            llm_meta=llm_meta,
        )
        diagnostics = (
            _DIAG_LIST.validate_json(row["diagnostics_json"]) if row["diagnostics_json"] else []
        )
        result = EvalResult(
            valid=row["valid"] == "True",
            diagnostics=diagnostics,
            violation_severity=float(row["violation_severity"]),
            energy_uj=_opt_float(row["energy_uj"]),
            latency_cycles=_opt_float(row["latency_cycles"]),
            area_mm2=_opt_float(row["area_mm2"]),
            edp=_opt_float(row["edp"]),
            backend=row["backend"],
            eval_time_s=0.0,
        )
    except (KeyError, ValueError) as exc:  # ValidationError adalah ValueError
        raise StoreError(f"baris evals.csv tidak dapat dibaca: {exc}") from exc
    return proposal, result


# -------------------------------------------------------------------------- validator
def _fail(msg: str) -> StoreError:
    return StoreError(msg)


def _int(row: Mapping[str, str], col: str, *, minimum: int | None = None) -> int:
    v = row[col]
    if not _INT_RE.fullmatch(v):
        raise _fail(f"kolom {col}: bukan bilangan bulat: {v!r}")
    n = int(v)
    if minimum is not None and n < minimum:
        raise _fail(f"kolom {col}: {n} < {minimum}")
    return n


def _opt_int_col(row: Mapping[str, str], col: str, *, minimum: int | None = None) -> int | None:
    return None if row[col] == "" else _int(row, col, minimum=minimum)


def _float(row: Mapping[str, str], col: str) -> float:
    v = row[col]
    try:
        x = float(v)
    except ValueError:
        raise _fail(f"kolom {col}: bukan bilangan: {v!r}") from None
    if not math.isfinite(x):
        raise _fail(f"kolom {col}: tidak berhingga/NaN: {v!r}")
    return x


def _opt_float_col(row: Mapping[str, str], col: str) -> float | None:
    return None if row[col] == "" else _float(row, col)


def _bool(row: Mapping[str, str], col: str) -> bool:
    v = row[col]
    if v not in ("True", "False"):
        raise _fail(f"kolom {col}: harus True/False, bukan {v!r}")
    return v == "True"


def validate_eval_row(row: Mapping[str, str]) -> None:
    """Periksa satu baris evals.csv terhadap skema dan invarian §7. Melempar StoreError."""
    cols = set(row)
    if cols != set(EVAL_COLUMNS):
        missing = sorted(set(EVAL_COLUMNS) - cols)
        extra = sorted(cols - set(EVAL_COLUMNS))
        raise _fail(f"kolom tidak sesuai skema: hilang={missing}, lebih={extra}")
    for c, v in row.items():
        if not isinstance(v, str):
            raise _fail(f"kolom {c}: nilai harus string, bukan {type(v).__name__}")

    seed = _int(row, "seed")
    it = _int(row, "iter", minimum=1)
    if row["stage"] not in STAGES:
        raise _fail(f"kolom stage: {row['stage']!r} tidak dikenal")
    if row["candidate_source"] not in CANDIDATE_SOURCES:
        raise _fail(f"kolom candidate_source: {row['candidate_source']!r} tidak dikenal")
    is_repair = _bool(row, "is_repair")
    parent = _opt_int_col(row, "parent_iter", minimum=1)
    if is_repair and (parent is None or parent >= it):
        raise _fail(f"iter {it}: is_repair=True memerlukan parent_iter < iter (ada {parent})")
    if parent is not None and parent >= it:
        raise _fail(f"iter {it}: parent_iter {parent} harus < iter")

    parts = row["run_id"].split("/")
    if len(parts) != 4 or parts[1:] != [row["workload"], row["method"], f"seed_{seed}"]:
        raise _fail(
            f"run_id {row['run_id']!r} tidak cocok dengan <exp_id>/<workload>/<method>/seed_<seed>"
            f" dari kolom workload/method/seed"
        )

    try:
        cfg = DesignConfig.from_json(row["config_json"])
    except ValueError as exc:
        raise _fail(f"config_json tidak valid: {exc}") from exc
    if cfg.to_json() != row["config_json"]:
        raise _fail("config_json bukan JSON kanonik (kunci tetap, tanpa spasi)")

    valid = _bool(row, "valid")
    _bool(row, "surrogate_trained")
    severity = _float(row, "violation_severity")
    if severity < 0:
        raise _fail("violation_severity < 0")
    for col in ("energy_uj", "latency_cycles", "area_mm2", "predicted_log_edp"):
        _opt_float_col(row, col)
    p_valid = _opt_float_col(row, "predicted_p_valid")
    if p_valid is not None and not 0.0 <= p_valid <= 1.0:
        raise _fail(f"predicted_p_valid {p_valid} di luar [0,1]")
    if row["backend"] == "":
        raise _fail("kolom backend kosong")
    for col in ("prompt_tokens", "completion_tokens", "llm_retries"):
        _opt_int_col(row, col, minimum=0)
    if _float(row, "wall_time_s") < 0:
        raise _fail("wall_time_s < 0")

    if row["diagnostics_json"] == "":
        diagnostics: list[Diagnostic] = []
    else:
        try:
            diagnostics = _DIAG_LIST.validate_json(row["diagnostics_json"])
        except ValidationError as exc:
            raise _fail(f"diagnostics_json tidak valid: {exc}") from exc
    if "|".join(d.code for d in diagnostics) != row["error_codes"]:
        raise _fail("error_codes tidak sama dengan kode di diagnostics_json (dipisah '|')")
    expected = violation_severity(diagnostics)
    if not math.isclose(severity, expected, rel_tol=1e-9, abs_tol=1e-9):
        raise _fail(f"violation_severity {severity} != Σ excess_ratio ({expected})")

    if valid:
        if diagnostics:
            raise _fail("valid=True tetapi diagnostics tidak kosong")
        if row["edp"] == "" or row["log10_edp"] == "":
            raise _fail("valid=True memerlukan edp dan log10_edp terisi")
        edp = _float(row, "edp")
        if edp <= 0:
            raise _fail(f"edp {edp} harus > 0")
        if not math.isclose(_float(row, "log10_edp"), math.log10(edp), rel_tol=0, abs_tol=1e-9):
            raise _fail("log10_edp tidak sama dengan log10(edp)")
    else:
        if not diagnostics:
            raise _fail("valid=False memerlukan minimal satu diagnosis")
        if row["edp"] != "" or row["log10_edp"] != "":
            raise _fail("valid=False tetapi edp/log10_edp terisi")


def validate_evals_rows(rows: Sequence[Mapping[str, str]]) -> None:
    """Periksa semua baris satu run: tiap baris valid, iter 1..n berurutan, tanpa duplikat."""
    seen: set[str] = set()
    first: Mapping[str, str] | None = None
    for i, row in enumerate(rows, start=1):
        validate_eval_row(row)
        if int(row["iter"]) != i:
            raise _fail(f"iter harus berurutan mulai 1: baris ke-{i} berisi iter {row['iter']}")
        if first is None:
            first = row
        for col in ("run_id", "method", "workload", "seed"):
            if row[col] != first[col]:
                raise _fail(f"iter {i}: kolom {col} berbeda dari baris pertama")
        if row["config_json"] in seen:
            raise _fail(f"iter {i}: konfigurasi duplikat dalam satu run")
        seen.add(row["config_json"])


def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, int | float) and not isinstance(v, bool)


def validate_meta(meta: Mapping[str, Any]) -> None:
    """Periksa meta.json (kunci persis `META_KEYS`, tipe, dan invarian status)."""
    keys = set(meta)
    if keys != set(META_KEYS):
        raise _fail(
            f"kunci meta tidak sesuai: hilang={sorted(set(META_KEYS) - keys)}, "
            f"lebih={sorted(keys - set(META_KEYS))}"
        )
    if meta["brief_version"] != BRIEF_VERSION:
        raise _fail(f"brief_version {meta['brief_version']!r} != {BRIEF_VERSION!r}")
    if meta["status"] not in STATUSES:
        raise _fail(f"status {meta['status']!r} tidak dikenal")
    for k in ("seed", "budget", "n_evals_done", "fallback_count", "convergence_warnings"):
        if not _is_int(meta[k]):
            raise _fail(f"meta.{k} harus bilangan bulat")
    if meta["budget"] < 1:
        raise _fail("meta.budget harus >= 1")
    if not 0 <= meta["n_evals_done"] <= meta["budget"]:
        raise _fail(f"meta.n_evals_done {meta['n_evals_done']} di luar 0..{meta['budget']}")
    if meta["fallback_count"] < 0 or meta["convergence_warnings"] < 0:
        raise _fail("fallback_count/convergence_warnings tidak boleh negatif")
    if not isinstance(meta["config_hash"], str) or not _SHA_RE.fullmatch(meta["config_hash"]):
        raise _fail("meta.config_hash harus sha256 heksadesimal (64 karakter)")
    expected_run = f"{meta['exp_id']}/{meta['workload']}/{meta['method']}/seed_{meta['seed']}"
    if meta["run_id"] != expected_run:
        raise _fail(f"meta.run_id {meta['run_id']!r} != {expected_run!r}")
    if not isinstance(meta["library_versions"], dict):
        raise _fail("meta.library_versions harus objek")
    if not isinstance(meta["started_utc"], str):
        raise _fail("meta.started_utc harus string")
    if meta["git_dirty"] is not None and not isinstance(meta["git_dirty"], bool):
        raise _fail("meta.git_dirty harus bool atau null")
    if meta["thinking_level"] is not None and not isinstance(meta["thinking_level"], str):
        raise _fail("meta.thinking_level harus string atau null")
    if meta["status"] == "aborted":
        if not isinstance(meta["abort_reason"], str) or not meta["abort_reason"]:
            raise _fail("status aborted memerlukan abort_reason")
    elif meta["abort_reason"] is not None:
        raise _fail("abort_reason hanya boleh terisi bila status aborted")
    if meta["status"] == "completed":
        if not isinstance(meta["finished_utc"], str):
            raise _fail("status completed memerlukan finished_utc")
        if meta["n_evals_done"] != meta["budget"]:
            raise _fail("status completed memerlukan n_evals_done == budget")


def validate_llm_log_entry(entry: Mapping[str, Any]) -> None:
    """Periksa satu entri llm_log.jsonl (kunci persis `LLM_LOG_KEYS`)."""
    keys = set(entry)
    if keys != set(LLM_LOG_KEYS):
        raise _fail(
            f"kunci llm_log tidak sesuai: hilang={sorted(set(LLM_LOG_KEYS) - keys)}, "
            f"lebih={sorted(keys - set(LLM_LOG_KEYS))}"
        )
    for k in ("run_id", "prompt", "model", "timestamp_utc"):
        if not isinstance(entry[k], str):
            raise _fail(f"llm_log.{k} harus string")
    if not _is_int(entry["iter"]) or entry["iter"] < 1:
        raise _fail("llm_log.iter harus bilangan bulat >= 1")
    if not _is_int(entry["attempt"]) or entry["attempt"] < 1:
        raise _fail("llm_log.attempt harus bilangan bulat >= 1")
    if entry["mode"] not in LLM_MODES:
        raise _fail(f"llm_log.mode {entry['mode']!r} tidak dikenal")
    if entry["parse_status"] not in PARSE_STATUSES:
        raise _fail(f"llm_log.parse_status {entry['parse_status']!r} tidak dikenal")
    if entry["response_raw"] is not None and not isinstance(entry["response_raw"], str):
        raise _fail("llm_log.response_raw harus string atau null")
    if entry["parsed_config"] is not None and not isinstance(entry["parsed_config"], dict):
        raise _fail("llm_log.parsed_config harus objek atau null")
    if entry["parse_status"] == "ok" and entry["parsed_config"] is None:
        raise _fail("parse_status ok memerlukan parsed_config")
    if not _is_num(entry["temperature"]):
        raise _fail("llm_log.temperature harus bilangan")
    for k in ("prompt_tokens", "completion_tokens"):
        if entry[k] is not None and (not _is_int(entry[k]) or entry[k] < 0):
            raise _fail(f"llm_log.{k} harus bilangan bulat >= 0 atau null")
    latency = entry["latency_s"]
    if latency is not None and (not _is_num(latency) or latency < 0):
        raise _fail("llm_log.latency_s harus bilangan >= 0 atau null")
    sha = entry["prompt_sha256"]
    if not isinstance(sha, str) or not _SHA_RE.fullmatch(sha):
        raise _fail("llm_log.prompt_sha256 harus sha256 heksadesimal (64 karakter)")


# ------------------------------------------------------------------------------ disk
def _fsync_dir(path: Path) -> None:
    """fsync direktori agar rename/pembuatan berkas tahan crash (dilewati bila tak didukung)."""
    flag = getattr(os, "O_DIRECTORY", None)
    if flag is None:
        return
    fd = os.open(path, os.O_RDONLY | flag)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _append_durable(path: Path, text: str) -> None:
    with path.open("a", encoding="utf-8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())


class RunStore:
    """Berkas satu run. Tulis evals.csv bertahap (flush+fsync per baris)."""

    def __init__(self, run_dir: Path | str) -> None:
        self.run_dir = Path(run_dir)

    @property
    def evals_path(self) -> Path:
        return self.run_dir / "evals.csv"

    @property
    def llm_log_path(self) -> Path:
        return self.run_dir / "llm_log.jsonl"

    @property
    def meta_path(self) -> Path:
        return self.run_dir / "meta.json"

    def exists(self) -> bool:
        return any(p.exists() for p in (self.evals_path, self.llm_log_path, self.meta_path))

    # -- pembuatan
    def create(self, meta: Mapping[str, Any]) -> None:
        """Buat run baru: meta dulu (agar run setengah jadi tetap dapat di-resume), lalu header."""
        if self.exists():
            raise _fail(f"run sudah ada di {self.run_dir}")
        validate_meta(meta)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.write_meta(meta)
        self.ensure_files()

    def ensure_files(self) -> None:
        """Lengkapi evals.csv (header) dan llm_log.jsonl (kosong) bila belum ada."""
        if not self.evals_path.exists():
            buf = io.StringIO()
            csv.writer(buf, lineterminator="\n").writerow(EVAL_COLUMNS)
            _append_durable(self.evals_path, buf.getvalue())
        if not self.llm_log_path.exists():
            _append_durable(self.llm_log_path, "")
        _fsync_dir(self.run_dir)

    # -- meta
    def write_meta(self, meta: Mapping[str, Any]) -> None:
        """Tulis meta.json secara atomik (berkas sementara + fsync + rename)."""
        validate_meta(meta)
        ordered = {k: meta[k] for k in META_KEYS}
        tmp = self.meta_path.with_name(self.meta_path.name + ".tmp")
        with tmp.open("w", encoding="utf-8", newline="\n") as f:  # LF di semua OS
            f.write(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.meta_path)
        _fsync_dir(self.run_dir)

    def read_meta(self) -> dict[str, Any]:
        try:
            meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise _fail(f"meta.json tidak ada di {self.run_dir}") from None
        except json.JSONDecodeError as exc:
            raise _fail(f"meta.json rusak: {exc}") from exc
        if not isinstance(meta, dict):
            raise _fail("meta.json harus berisi objek")
        validate_meta(meta)
        return meta

    # -- evals.csv
    def append_eval(self, row: Mapping[str, str]) -> None:
        """Validasi lalu tambahkan satu baris (flush+fsync). Baris tak valid tidak ditulis."""
        validate_eval_row(row)
        expected_iter = self._count_rows() + 1
        if int(row["iter"]) != expected_iter:
            raise _fail(f"iter {row['iter']} bukan lanjutan evals.csv (berikutnya {expected_iter})")
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerow([row[c] for c in EVAL_COLUMNS])
        _append_durable(self.evals_path, buf.getvalue())

    def _read_raw(self) -> list[list[str]]:
        try:
            with self.evals_path.open(newline="", encoding="utf-8") as f:
                records = list(csv.reader(f))
        except FileNotFoundError:
            raise _fail(f"evals.csv tidak ada di {self.run_dir}") from None
        except csv.Error as exc:
            raise _fail(f"evals.csv rusak: {exc}") from exc
        if not records or tuple(records[0]) != EVAL_COLUMNS:
            raise _fail("header evals.csv tidak sesuai urutan kolom §7")
        return records

    def _count_rows(self) -> int:
        return len(self._read_raw()) - 1

    def read_evals(self, *, validate: bool = True) -> list[dict[str, str]]:
        """Baca semua baris. Baris terpotong/rusak → StoreError (tidak diperbaiki diam-diam)."""
        records = self._read_raw()
        rows: list[dict[str, str]] = []
        for n, rec in enumerate(records[1:], start=1):
            if len(rec) != len(EVAL_COLUMNS):
                raise _fail(
                    f"evals.csv baris data ke-{n} punya {len(rec)} kolom, seharusnya "
                    f"{len(EVAL_COLUMNS)} (kemungkinan terpotong)"
                )
            rows.append(dict(zip(EVAL_COLUMNS, rec, strict=True)))
        if validate:
            validate_evals_rows(rows)
        return rows

    # -- llm_log.jsonl
    def append_llm_log(self, entry: Mapping[str, Any]) -> None:
        validate_llm_log_entry(entry)
        ordered = {k: entry[k] for k in LLM_LOG_KEYS}
        _append_durable(self.llm_log_path, json.dumps(ordered, ensure_ascii=False) + "\n")

    def read_llm_log(self) -> list[dict[str, Any]]:
        try:
            text = self.llm_log_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise _fail(f"llm_log.jsonl tidak ada di {self.run_dir}") from None
        entries: list[dict[str, Any]] = []
        for n, line in enumerate(text.splitlines(), start=1):
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as exc:
                raise _fail(f"llm_log.jsonl baris {n} rusak: {exc}") from exc
            validate_llm_log_entry(entry)
            entries.append(entry)
        return entries
