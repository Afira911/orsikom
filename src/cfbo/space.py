"""DesignSpace (brief §3, §7). Milik Orang 1.

Modul murni: tanpa I/O dan tanpa global state. Semua keacakan datang dari `rng` argumen.

Pasangan (t1, t2) tiap dimensi D = semua pasangan bilangan bulat positif dengan t1*t2 | D
(t1 = ukuran tile L1, t2 = jumlah tile L1 per tile L2).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Literal

import numpy as np

from cfbo.contracts import ArchSpec, DesignConfig, Workload

Dim = Literal["M", "N", "K"]

N_FEATURES = 16


def divisors(n: int) -> list[int]:
    """Pembagi positif n, urut naik."""
    if n < 1:
        raise ValueError("n harus >= 1")
    small = [d for d in range(1, math.isqrt(n) + 1) if n % d == 0]
    return sorted({*small, *(n // d for d in small)})


def factor_pairs(d: int) -> list[tuple[int, int]]:
    """Semua (t1, t2) dengan t1*t2 membagi d; urut menurut T=t1*t2 lalu t1."""
    return [(t1, total // t1) for total in divisors(d) for t1 in divisors(total)]


def count_factor_pairs(d: int) -> int:
    """Banyak pasangan = Σ_{T | d} (banyak pembagi T)."""
    return sum(len(divisors(total)) for total in divisors(d))


def _log2_minmax(values: Sequence[float]) -> tuple[float, float]:
    logs = [math.log2(v) for v in values]
    return min(logs), max(logs)


def _scaled(value: float, lo: float, hi: float) -> float:
    """log2(value) dinormalkan min-max ke [0,1]; 0 bila rentang nol."""
    if hi == lo:
        return 0.0
    return (math.log2(value) - lo) / (hi - lo)


class DesignSpace:
    """Ruang desain untuk satu workload dan satu arsitektur."""

    def __init__(self, workload: Workload, arch: ArchSpec) -> None:
        self.workload = workload
        self.arch = arch
        self._dims: dict[Dim, int] = {"M": workload.M, "N": workload.N, "K": workload.K}
        self._pairs: dict[Dim, list[tuple[int, int]]] = {
            d: factor_pairs(size) for d, size in self._dims.items()
        }
        self._pe: list[tuple[int, int]] = [(p[0], p[1]) for p in arch.pe_array_options]
        self._pe_set = set(self._pe)
        self._b_l1 = set(arch.b_l1_options)
        self._b_l2 = set(arch.b_l2_options)
        # rentang log2 untuk 4 fitur arsitektur: px, py, b_l1, b_l2
        self._px_range = _log2_minmax([p[0] for p in self._pe])
        self._py_range = _log2_minmax([p[1] for p in self._pe])
        self._b1_range = _log2_minmax(arch.b_l1_options)
        self._b2_range = _log2_minmax(arch.b_l2_options)

    # ------------------------------------------------------------------ ukuran
    def pairs(self, dim: Dim) -> list[tuple[int, int]]:
        """Salinan daftar pasangan (t1, t2) valid untuk dimensi `dim`."""
        return list(self._pairs[dim])

    def size(self) -> int:
        """Jumlah titik ruang desain = Π_d Σ_{T|D}d(T) × |loop| × |PE| × |b_l1| × |b_l2|."""
        total = 1
        for d in self._dims.values():
            total *= count_factor_pairs(d)
        total *= len(self.arch.loop_orders) * len(self._pe)
        total *= len(self.arch.b_l1_options) * len(self.arch.b_l2_options)
        return total

    # ---------------------------------------------------------------- sampling
    def sample(self, rng: np.random.Generator) -> DesignConfig:
        """Satu config acak: seragam atas pasangan per dimensi dan atas tiap opsi kategorikal."""
        tm1, tm2 = self._pairs["M"][int(rng.integers(len(self._pairs["M"])))]
        tn1, tn2 = self._pairs["N"][int(rng.integers(len(self._pairs["N"])))]
        tk1, tk2 = self._pairs["K"][int(rng.integers(len(self._pairs["K"])))]
        loop_order = self.arch.loop_orders[int(rng.integers(len(self.arch.loop_orders)))]
        px, py = self._pe[int(rng.integers(len(self._pe)))]
        b_l1 = self.arch.b_l1_options[int(rng.integers(len(self.arch.b_l1_options)))]
        b_l2 = self.arch.b_l2_options[int(rng.integers(len(self.arch.b_l2_options)))]
        return DesignConfig(
            tm1=tm1, tn1=tn1, tk1=tk1, tm2=tm2, tn2=tn2, tk2=tk2,
            loop_order=loop_order, px=px, py=py, b_l1=b_l1, b_l2=b_l2,
        )  # fmt: skip

    def candidates(
        self,
        n: int,
        rng: np.random.Generator,
        exclude: Iterable[str] | None = None,
    ) -> list[DesignConfig]:
        """n config berbeda, tidak ada yang hash-nya ada di `exclude` (kumpulan config_hash).

        Gagal keras (tanpa mengembalikan hasil sebagian): ValueError bila n > size(),
        RuntimeError bila ruang hampir habis sehingga n tak tercapai dalam batas percobaan.
        """
        if n < 0:
            raise ValueError("n harus >= 0")
        if n > self.size():
            raise ValueError(f"meminta {n} kandidat, ukuran ruang hanya {self.size()}")
        seen: set[str] = set(exclude) if exclude is not None else set()
        out: list[DesignConfig] = []
        max_attempts = 200 * n + 10_000
        attempts = 0
        while len(out) < n:
            if attempts >= max_attempts:
                raise RuntimeError(
                    f"hanya {len(out)} dari {n} kandidat baru ditemukan dalam "
                    f"{max_attempts} percobaan; ruang hampir habis"
                )
            attempts += 1
            cfg = self.sample(rng)
            h = cfg.config_hash()
            if h in seen:
                continue
            seen.add(h)
            out.append(cfg)
        return out

    # ---------------------------------------------------------------- domain
    def options_ok(self, cfg: DesignConfig) -> bool:
        """Opsi kategorikal sah: loop_order, (px,py), b_l1, b_l2 terdaftar di arsitektur.

        Tidak memeriksa pembagian tile (t1*t2 | D). Dipakai parser LLM untuk "di luar domain":
        config dengan tile tak habis membagi tetap dievaluasi dan mendapat diagnosis
        FACTOR_DIVISIBILITY_ERROR dari ConstraintChecker (keputusan M2 #1, opsi 2).
        """
        return (
            cfg.loop_order in self.arch.loop_orders
            and (cfg.px, cfg.py) in self._pe_set
            and cfg.b_l1 in self._b_l1
            and cfg.b_l2 in self._b_l2
        )

    def contains(self, cfg: DesignConfig) -> bool:
        """Apakah cfg anggota ruang: t1*t2 | D tiap dimensi, dan opsi arsitektur terdaftar.

        Ini keanggotaan domain, BUKAN validitas kendala (itu tugas ConstraintChecker).
        Dipakai untuk sample/pool GP; untuk usulan LLM gunakan `options_ok`.
        """
        w = self.workload
        factors_ok = (
            w.M % (cfg.tm1 * cfg.tm2) == 0
            and w.N % (cfg.tn1 * cfg.tn2) == 0
            and w.K % (cfg.tk1 * cfg.tk2) == 0
        )
        return factors_ok and self.options_ok(cfg)

    # ---------------------------------------------------------------- encoder
    def encode(self, cfgs: Sequence[DesignConfig]) -> np.ndarray:
        """Encoder 16 fitur (brief §6) -> array (n, 16).

        0-5  : log2(t)/log2(D) untuk tm1,tn1,tk1,tm2,tn2,tk2 (0 bila D=1)
        6-11 : one-hot loop_order menurut urutan arch.loop_orders
        12-15: log2 min-max untuk px, py, b_l1, b_l2 (rentang dari opsi arsitektur)
        """
        w = self.workload
        dim_of_feature = (w.M, w.N, w.K, w.M, w.N, w.K)
        n_loops = len(self.arch.loop_orders)
        if 6 + n_loops + 4 != N_FEATURES:
            raise ValueError(f"encoder mengharapkan 6 loop_order, ada {n_loops}")
        x = np.zeros((len(cfgs), N_FEATURES), dtype=np.float64)
        for i, c in enumerate(cfgs):
            tiles = (c.tm1, c.tn1, c.tk1, c.tm2, c.tn2, c.tk2)
            for j, (t, d) in enumerate(zip(tiles, dim_of_feature, strict=True)):
                x[i, j] = math.log2(t) / math.log2(d) if d > 1 else 0.0
            x[i, 6 + self.arch.loop_orders.index(c.loop_order)] = 1.0
            x[i, 12] = _scaled(c.px, *self._px_range)
            x[i, 13] = _scaled(c.py, *self._py_range)
            x[i, 14] = _scaled(c.b_l1, *self._b1_range)
            x[i, 15] = _scaled(c.b_l2, *self._b2_range)
        return x

    # --------------------------------------------------------------- deskripsi
    def describe(self) -> str:
        """Deskripsi domain untuk prompt LLM. Deterministik."""
        w, a = self.workload, self.arch
        lines = [
            f"Workload GEMM {w.id}: M={w.M}, N={w.N}, K={w.K}.",
            "Design parameters (11):",
            "- tm1, tn1, tk1: L1 tile sizes along M, N, K (positive integers).",
            "- tm2, tn2, tk2: number of L1 tiles per L2 tile along M, N, K (positive integers).",
            "  L2 tile extents are TM=tm1*tm2, TN=tn1*tn2, TK=tk1*tk2;"
            " each must divide its dimension:",
            f"  TM must divide M={w.M}; divisors of M: {divisors(w.M)}",
            f"  TN must divide N={w.N}; divisors of N: {divisors(w.N)}",
            f"  TK must divide K={w.K}; divisors of K: {divisors(w.K)}",
            f"- loop_order: one of {list(a.loop_orders)} (outermost to innermost;"
            " applies at the L2 and DRAM levels).",
            f"- (px, py): PE array shape, one of {self._pe}.",
            f"- b_l1: L1 register file size in bytes per PE, one of {list(a.b_l1_options)}.",
            f"- b_l2: L2 SRAM size in KB, one of {list(a.b_l2_options)}.",
        ]
        return "\n".join(lines)
