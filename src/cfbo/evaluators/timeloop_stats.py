"""Parser `timeloop-model.stats.txt` (brief §5, M4). Milik Orang 1.

Alasan ada: `OutputStats.accesses` kosong pada image Timeloop yang dipakai, jadi jumlah akses
per level dan per tensor dibaca dari berkas teks. Aturan (diverifikasi pada stats asli): akses
satu tensor di satu level = (reads + fills + updates per-instance) x instans terpakai, dan
total level = jumlah ketiga tensor; angka itu sama dengan keluaran `summarize.py` di kontainer.

Parser gagal keras (`TimeloopStatsError`) pada format yang tak dikenali; tidak ada nilai
default diam-diam.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

__all__ = ["LevelStats", "TensorStats", "TimeloopStats", "TimeloopStatsError", "parse_stats"]

TENSORS = ("Weights", "Inputs", "Outputs")


class TimeloopStatsError(ValueError):
    """Isi stats.txt tidak sesuai format yang teramati."""


@dataclass(frozen=True)
class TensorStats:
    accesses: int  # (reads + fills + updates per-instance) x instans terpakai
    energy_pj: float  # "Energy (total)" blok tensor, termasuk semua instans


@dataclass(frozen=True)
class LevelStats:
    tensors: dict[str, TensorStats] = field(default_factory=dict)

    @property
    def accesses(self) -> int:
        return sum(t.accesses for t in self.tensors.values())

    @property
    def energy_pj(self) -> float:
        return sum(t.energy_pj for t in self.tensors.values())


@dataclass(frozen=True)
class TimeloopStats:
    cycles: int
    computes: int
    utilization_pct: float
    energy_uj: float
    levels: dict[str, LevelStats]  # level penyimpanan bertensor, urutan seperti di berkas


_LEVEL = re.compile(r"^=== (\w+) ===\s*$")
_TENSOR = re.compile(r"^\s{4}(Weights|Inputs|Outputs):\s*$")
_INSTANCES = re.compile(r"^\s*Utilized instances \(max\)\s*:\s*(\d+)")
_ACCESS = re.compile(r"^\s*Scalar (?:reads|fills|updates) \(per-instance\)\s*:\s*(\d+)")
_ENERGY = re.compile(r"^\s*Energy \(total\)\s*:\s*([0-9.eE+-]+) pJ")  # bukan "Temporal ... (total)"
_SUMMARY_NUM = {
    "cycles": re.compile(r"^Cycles:\s*(\d+)\s*$", re.M),
    "computes": re.compile(r"^Computes = (\d+)\s*$", re.M),
    "utilization_pct": re.compile(r"^Utilization:\s*([0-9.]+)%\s*$", re.M),
    "energy_uj": re.compile(r"^Energy:\s*([0-9.]+) uJ\s*$", re.M),
}


def _summary_value(text: str, key: str) -> float:
    m = _SUMMARY_NUM[key].search(text)
    if m is None:
        raise TimeloopStatsError(f"baris ringkasan '{key}' tidak ditemukan di stats.txt")
    return float(m.group(1))


def parse_stats(text: str) -> TimeloopStats:
    """Parse isi `timeloop-model.stats.txt`; lihat modul untuk aturan hitungnya."""
    head, sep, _ = text.partition("\nSummary Stats")
    if not sep:
        raise TimeloopStatsError("bagian 'Summary Stats' tidak ada; bukan stats.txt Timeloop")

    levels: dict[str, dict[str, TensorStats]] = {}
    level: str | None = None
    tensor: str | None = None
    instances = 1
    accesses = 0
    energy: float | None = None

    def close() -> None:
        nonlocal tensor
        if level is not None and tensor is not None:
            if energy is None:
                raise TimeloopStatsError(f"'Energy (total)' tidak ada pada {level}/{tensor}")
            levels.setdefault(level, {})[tensor] = TensorStats(accesses * instances, energy)
        tensor = None

    for line in head.splitlines():
        m = _LEVEL.match(line.strip())
        if m:
            close()
            level = m.group(1)
            continue
        m = _TENSOR.match(line)
        if m and level is not None:
            close()
            tensor, instances, accesses, energy = m.group(1), 1, 0, None
            continue
        if tensor is None:
            continue
        if (m := _INSTANCES.match(line)) is not None:
            instances = int(m.group(1))
        elif (m := _ACCESS.match(line)) is not None:
            accesses += int(m.group(1))
        elif (m := _ENERGY.match(line)) is not None:
            energy = float(m.group(1))
    close()

    storage = {name: LevelStats(tensors=t) for name, t in levels.items()}
    for name, lv in storage.items():
        if set(lv.tensors) != set(TENSORS):
            raise TimeloopStatsError(
                f"level {name}: blok tensor {sorted(lv.tensors)} tidak lengkap"
            )
    if not storage:
        raise TimeloopStatsError("tidak ada level penyimpanan bertensor di stats.txt")

    return TimeloopStats(
        cycles=int(_summary_value(text, "cycles")),
        computes=int(_summary_value(text, "computes")),
        utilization_pct=_summary_value(text, "utilization_pct"),
        energy_uj=_summary_value(text, "energy_uj"),
        levels=storage,
    )
