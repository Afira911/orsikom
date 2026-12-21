"""Penurunan pemetaan Timeloop dan pembuat YAML (brief §5, M4). Milik Orang 1.

Dari 11 parameter `DesignConfig` ke tiga berkas `timeloop-model` (arsitektur, mapping, problem
GEMM). Semua sintaks di sini sudah teramati bekerja pada contoh 04 bawaan dan pada 7 kasus
smoke (`tests/fixtures/timeloop_smoke`); tes mencocokkan keluaran modul ini dengan berkas
masukan kasus smoke persis.

Pemetaan (lihat docs/timeloop_mapping.md):

* DRAM (`MainMemory`, temporal): n_d = D / (t_d1·t_d2).
* L2 (`GlobalBuffer`, temporal): M = tm2/ux, N = tn2/uy, K = tk2.
* Spasial: `PE_row` memetakan M dengan ux, `PE_col` memetakan N dengan uy (K tidak spasial).
* L1 (`RegisterFile`, temporal): tm1, tn1, tk1.
* `loop_order` (luar -> dalam) ditulis TERBALIK pada `permutation` (Timeloop: dalam -> luar)
  di DRAM dan GlobalBuffer.

Penyimpangan dari `analytical_v2`: Timeloop butuh faktorisasi persis, jadi
ux = pembagi terbesar dari tm2 yang <= px (bukan min(px, tm2)); uy serupa. Hasilnya sama bila
tm2 <= px atau px membagi tm2.

Presisi: Timeloop memakai SATU lebar data (8 bit) untuk semua tensor; koreksi output 4 B
dilakukan sisi host (lihat `timeloop.py`), bukan di spesifikasi ini.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from cfbo.contracts import DesignConfig, Workload

__all__ = ["TimeloopMapping", "derive_mapping", "largest_divisor_le", "render", "write_case"]

GB_WORD_BYTES = 8  # lebar GlobalBuffer 64 bit = 8 byte per baris -> depth = b_l2*1024/8

_ARCH = """\
architecture:
  version: 0.4
  nodes:
  - !Container
    name: System
    attributes:
      technology: "40nm"
      global_cycle_seconds: 1e-9

  - !Component
    name: MainMemory
    class: DRAM
    attributes:
      width: 256
      depth: 1073741824
      datawidth: 8

  - !Component
    name: GlobalBuffer
    class: SRAM
    attributes:
      depth: {gb_depth}
      width: 64
      datawidth: 8

  - !Container
    name: PE_row
    spatial: {{meshX: {px}}}

  - !Container
    name: PE_col
    spatial: {{meshX: {py}}}

  - !Component
    name: RegisterFile
    class: regfile
    attributes:
      depth: {rf_depth}
      width: 8
      datawidth: 8

  - !Component
    name: MACC
    class: intmac
    attributes:
      width: 8
"""

_MAP = """\
mapping:
  - target: MainMemory
    type: temporal
    factors: M={dm} N={dn} K={dk}
    permutation: {perm}

  - target: GlobalBuffer
    type: temporal
    factors: M={lm} N={ln} K={lk}
    permutation: {perm}

  - target: PE_row
    type: spatial
    factors: M={ux} N=1 K=1
    permutation: KNM

  - target: PE_col
    type: spatial
    factors: M=1 N={uy} K=1
    permutation: KNM

  - target: RegisterFile
    type: temporal
    factors: M={tm1} N={tn1} K={tk1}
    permutation: KNM
"""

_PROB = """\
problem:
  version: 0.4
  shape:
    name: GEMM
    dimensions: [ M, N, K ]
    data_spaces:
    - name: Weights
      projection:
      - [ [K] ]
      - [ [N] ]
    - name: Inputs
      projection:
      - [ [M] ]
      - [ [K] ]
    - name: Outputs
      projection:
      - [ [M] ]
      - [ [N] ]
      read_write: True

  instance:
    M: {M}
    N: {N}
    K: {K}
"""


@dataclass(frozen=True)
class TimeloopMapping:
    """Faktor loop per level (tiap dimensi M/N/K), sudah faktorisasi persis."""

    ux: int
    uy: int
    dram: dict[str, int]
    l2: dict[str, int]
    l1: dict[str, int]


def largest_divisor_le(n: int, limit: int) -> int:
    """Pembagi terbesar n yang tidak melebihi `limit` (>= 1)."""
    if n < 1 or limit < 1:
        raise ValueError(f"n dan limit harus >= 1 (n={n}, limit={limit})")
    return max(d for d in range(1, min(n, limit) + 1) if n % d == 0)


def derive_mapping(workload: Workload, cfg: DesignConfig) -> TimeloopMapping:
    """Faktor loop tiap level. Gagal keras bila tile L2 tidak membagi dimensi."""
    tm, tn, tk = cfg.tm1 * cfg.tm2, cfg.tn1 * cfg.tn2, cfg.tk1 * cfg.tk2
    if workload.M % tm or workload.N % tn or workload.K % tk:
        raise ValueError(
            f"tile L2 ({tm},{tn},{tk}) tidak membagi ({workload.M},{workload.N},{workload.K})"
        )
    ux = largest_divisor_le(cfg.tm2, cfg.px)
    uy = largest_divisor_le(cfg.tn2, cfg.py)
    return TimeloopMapping(
        ux=ux,
        uy=uy,
        dram={"M": workload.M // tm, "N": workload.N // tn, "K": workload.K // tk},
        l2={"M": cfg.tm2 // ux, "N": cfg.tn2 // uy, "K": cfg.tk2},
        l1={"M": cfg.tm1, "N": cfg.tn1, "K": cfg.tk1},
    )


def render(workload: Workload, cfg: DesignConfig) -> dict[str, str]:
    """Isi `arch.yaml`, `map.yaml`, `prob.yaml` untuk satu config."""
    m = derive_mapping(workload, cfg)
    perm = cfg.loop_order[::-1]  # brief: luar -> dalam; Timeloop: dalam -> luar
    return {
        "arch.yaml": _ARCH.format(
            gb_depth=cfg.b_l2 * 1024 // GB_WORD_BYTES, px=cfg.px, py=cfg.py, rf_depth=cfg.b_l1
        ),
        "map.yaml": _MAP.format(
            dm=m.dram["M"],
            dn=m.dram["N"],
            dk=m.dram["K"],
            lm=m.l2["M"],
            ln=m.l2["N"],
            lk=m.l2["K"],
            ux=m.ux,
            uy=m.uy,
            tm1=m.l1["M"],
            tn1=m.l1["N"],
            tk1=m.l1["K"],
            perm=perm,
        ),  # fmt: skip
        "prob.yaml": _PROB.format(M=workload.M, N=workload.N, K=workload.K),
    }


def write_case(case_dir: Path | str, workload: Workload, cfg: DesignConfig) -> Path:
    """Tulis tiga berkas masukan ke `case_dir` (dibuat bila belum ada)."""
    case = Path(case_dir)
    case.mkdir(parents=True, exist_ok=True)
    for name, text in render(workload, cfg).items():
        (case / name).write_text(text, encoding="utf-8", newline="\n")
    return case
