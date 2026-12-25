"""Adapter Timeloop (brief §5, M4). Milik Orang 1.

Dipakai hanya bila gerbang M4 lulus. Alur satu evaluasi (config sudah lolos ConstraintChecker):

1. tulis `arch.yaml`, `map.yaml`, `prob.yaml` ke folder bersama host <-> kontainer;
2. jalankan `timeloop_worker.py` di kontainer lewat `docker exec` (Timeloop sungguhan, bukan
   tiruan); worker menulis `result.json` dan `out/timeloop-model.stats.txt`;
3. energi/siklus dibaca dari `result.json`, jumlah akses dari stats.txt (`timeloop_stats`).

Tiga penyesuaian sisi host, karena arsitektur Timeloop kita memakai SATU lebar data (8 bit)
dan tanpa batas bandwidth (lihat docs/timeloop_mapping.md):

* **Presisi.** Energi level GlobalBuffer dan MainMemory per tensor dikalikan `byte/1`
  (input 1 B, weight 1 B, output 4 B dari `ArchSpec`). RegisterFile TIDAK dikalikan, sama
  dengan `analytical_v2` (energi RF per akses tanpa faktor lebar). Ini perkiraan linear:
  energi per akses diasumsikan tetap untuk word yang lebih lebar.
* **Latensi.** latensi = max(siklus Timeloop, byte_GlobalBuffer / sram_bytes_per_cycle,
  byte_MainMemory / dram_bytes_per_cycle), dengan byte = akses Timeloop x byte per tensor dan
  bandwidth dari `configs/arch.yaml` (nilai yang sama dengan `analytical_v2`). Tanpa suku ini,
  siklus Timeloop murni = siklus compute dan `loop_order` hampir tak berpengaruh pada latensi.
  Dapat dimatikan (`bandwidth_bound=False`).
* **Area.** Diambil dari ConstraintChecker, sama untuk semua backend (`Ppa.area_mm2=None`).

Galat worker (`status: error`) dan kegagalan infrastruktur (docker tak terjangkau, `result.json`
tak terbentuk) sama-sama dilempar sebagai `TimeloopRunError` sehingga run dibatalkan (brief
v3.3 §5). Tidak ada yang dicatat sebagai TIMELOOP_MAPPING_REJECTED sampai pesan penolakan asli
Timeloop teramati dan disepakati. `CFBO_TIMELOOP_IMAGE_TAG` wajib diisi.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from cfbo.contracts import ArchSpec, DesignConfig, Workload
from cfbo.evaluators.base import CheckedEvaluator, Ppa
from cfbo.evaluators.timeloop_spec import write_case
from cfbo.evaluators.timeloop_stats import TimeloopStats, parse_stats

__all__ = ["CaseRunner", "DockerRunner", "TimeloopEvaluator", "TimeloopRunError"]

ENV_CONTAINER = "CFBO_TIMELOOP_CONTAINER"
ENV_HOST_DIR = "CFBO_TIMELOOP_HOST_DIR"
ENV_CONTAINER_DIR = "CFBO_TIMELOOP_CONTAINER_DIR"
ENV_IMAGE_TAG = "CFBO_TIMELOOP_IMAGE_TAG"

_TL_WORD_BYTES = 1  # lebar data Timeloop: 8 bit untuk semua tensor
_PRECISION_LEVELS = ("GlobalBuffer", "MainMemory")  # RegisterFile tidak dikoreksi (lihat atas)


class TimeloopRunError(RuntimeError):
    """Timeloop tak bisa memberi hasil (konfigurasi, infrastruktur, atau galat worker)."""


class CaseRunner(Protocol):
    host_root: Path

    def __call__(self, case_dir: Path) -> dict[str, Any]:
        """Jalankan worker untuk `case_dir` (di bawah `host_root`); kembalikan result.json."""


class DockerRunner:
    """Menjalankan `timeloop_worker.py` di kontainer yang folder kerjanya dibagi dengan host."""

    def __init__(
        self,
        container: str,
        host_root: Path | str,
        container_root: str,
        worker: str | None = None,
        *,
        run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        timeout_s: float = 600.0,
    ) -> None:
        self.container = container
        self.host_root = Path(host_root)
        self.container_root = container_root.rstrip("/")
        self.worker = worker or f"{self.container_root}/timeloop_worker.py"
        self._run = run
        self.timeout_s = timeout_s

    @classmethod
    def from_env(cls) -> DockerRunner:
        missing = [
            k for k in (ENV_CONTAINER, ENV_HOST_DIR, ENV_CONTAINER_DIR) if not os.environ.get(k)
        ]
        if missing:
            raise TimeloopRunError(
                "backend timeloop butuh variabel lingkungan: "
                f"{', '.join(missing)} "
                "(nama kontainer, folder bersama di host, dan path folder itu di kontainer)"
            )
        return cls(
            container=os.environ[ENV_CONTAINER],
            host_root=os.environ[ENV_HOST_DIR],
            container_root=os.environ[ENV_CONTAINER_DIR],
        )

    def __call__(self, case_dir: Path) -> dict[str, Any]:
        rel = case_dir.relative_to(self.host_root).as_posix()
        result_path = case_dir / "result.json"
        result_path.unlink(missing_ok=True)  # hasil basi tak boleh terbaca bila docker gagal
        cmd = [
            "docker",
            "exec",
            self.container,
            "python3",
            self.worker,
            f"{self.container_root}/{rel}",
        ]
        try:
            proc = self._run(cmd, capture_output=True, text=True, timeout=self.timeout_s)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise TimeloopRunError(f"docker exec gagal dijalankan: {exc!r}") from exc
        # worker: exit 0 = semua ok, 1 = ada kasus error (tercatat di result.json), lainnya = infra
        if proc.returncode not in (0, 1) or not result_path.is_file():
            raise TimeloopRunError(
                f"worker tidak menghasilkan result.json (exit {proc.returncode}): "
                f"{(proc.stderr or proc.stdout or '').strip()}"
            )
        loaded = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise TimeloopRunError(f"result.json bukan objek JSON: {result_path}")
        return loaded


class TimeloopEvaluator(CheckedEvaluator):
    """Backend Timeloop. Konstruktor minimum `TimeloopEvaluator(workload, arch)` (antarmuka M5)."""

    version = "gemm-v1+host-prec+host-bw"

    def __init__(
        self,
        workload: Workload,
        arch: ArchSpec,
        *,
        runner: CaseRunner | None = None,
        image_tag: str | None = None,
        bandwidth_bound: bool = True,
        **kw: Any,
    ) -> None:
        super().__init__(workload, arch, **kw)
        self.runner: CaseRunner = runner if runner is not None else DockerRunner.from_env()
        tag = (image_tag or os.environ.get(ENV_IMAGE_TAG) or "").strip()
        if tag in ("", "unspecified"):
            raise TimeloopRunError(
                f"backend timeloop wajib diberi tag image: isi {ENV_IMAGE_TAG} (brief v3.3 §5)"
            )
        self.name = f"timeloop@{tag}"
        self.bandwidth_bound = bandwidth_bound

    # ------------------------------------------------------------------ PPA
    def case_dir(self, cfg: DesignConfig) -> Path:
        """Folder kasus (di folder bersama) untuk `cfg`; dipakai juga oleh pemeriksa gerbang."""
        return self.runner.host_root / f"{self.workload.id}_{cfg.config_hash()[:16]}"

    def _ppa(self, cfg: DesignConfig) -> Ppa:
        case = self.case_dir(cfg)
        write_case(case, self.workload, cfg)
        result = self.runner(case)
        if result.get("status") != "ok":
            raise TimeloopRunError(
                f"worker Timeloop gagal untuk {case}: {result.get('error') or 'tanpa pesan galat'}"
            )
        stats = parse_stats((case / result["stats_file"]).read_text(encoding="utf-8"))
        if stats.cycles != int(result["cycles"]):
            raise TimeloopRunError(
                f"siklus result.json ({result['cycles']}) != stats.txt ({stats.cycles}) di {case}"
            )
        return Ppa(
            energy_uj=self._energy_uj(result, stats),
            latency_cycles=self._latency_cycles(stats),
        )

    def _tensor_bytes(self) -> dict[str, int]:
        pr = self.arch.precision_bytes
        return {"Weights": pr.weight, "Inputs": pr.input, "Outputs": pr.output}

    def _energy_uj(self, result: dict[str, Any], stats: TimeloopStats) -> float:
        base_pj = sum(float(v) for v in result["energy_j"].values()) * 1e12
        extra_pj = 0.0
        for level in _PRECISION_LEVELS:
            for tensor, nbytes in self._tensor_bytes().items():
                extra_pj += (nbytes / _TL_WORD_BYTES - 1) * stats.levels[level].tensors[
                    tensor
                ].energy_pj
        return (base_pj + extra_pj) / 1e6

    def _latency_cycles(self, stats: TimeloopStats) -> float:
        latency = float(stats.cycles)
        if not self.bandwidth_bound:
            return latency
        an = self.arch.analytical
        nbytes = self._tensor_bytes()

        def traffic(level: str) -> float:
            return float(
                sum(t.accesses * nbytes[name] for name, t in stats.levels[level].tensors.items())
            )

        return max(
            latency,
            traffic("GlobalBuffer") / an.sram_bytes_per_cycle,
            traffic("MainMemory") / an.dram_bytes_per_cycle,
        )
