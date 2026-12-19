"""Tes M1: configs/arch.yaml dan workload YAML termuat dengan nilai brief §3-5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from cfbo.contracts import ArchSpec, Workload

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    return data


def test_arch_yaml_loads_with_brief_values() -> None:
    a = ArchSpec.model_validate(_load(CONFIGS / "arch.yaml"))
    p = a.precision_bytes
    assert (p.input, p.weight, p.output) == (1, 1, 4)
    assert [tuple(p) for p in a.pe_array_options] == [
        (8, 8), (16, 8), (16, 16), (32, 16), (32, 32), (64, 32),
    ]  # fmt: skip
    assert a.pe_max == 1024
    assert a.b_l1_options == [64, 128, 256, 512, 1024, 2048]
    assert a.b_l2_options == [32, 64, 128, 256, 512, 1024]
    assert a.loop_orders == ["MNK", "MKN", "NMK", "NKM", "KMN", "KNM"]
    assert a.area.a_max_mm2 == 5.0
    assert a.area.overhead_factor == 1.15
    assert a.area.pe_mm2 == 0.0008
    assert a.area.rf_mm2_per_kb_per_pe == 0.004
    assert a.area.sram_mm2_per_kb == 0.002


def test_arch_yaml_analytical_coefficients() -> None:
    an = ArchSpec.model_validate(_load(CONFIGS / "arch.yaml")).analytical
    assert an.dram_pj_per_byte == 80
    assert an.sram_pj_per_byte_ref == 8
    assert an.sram_ref_kb == 256
    assert an.rf_pj_per_access_ref == 0.15
    assert an.rf_ref_bytes == 512
    assert an.rf_accesses_per_mac == 10
    assert an.mac_pj == 0.8
    assert an.sram_bytes_per_cycle == 128
    assert an.dram_bytes_per_cycle == 16


@pytest.mark.parametrize(
    ("fname", "wid", "m", "n", "k"),
    [
        ("resnet50_conv3x.yaml", "resnet50_conv3x", 784, 128, 1152),
        ("bert_ffn.yaml", "bert_ffn", 512, 3072, 768),
    ],
)
def test_workload_yaml(fname: str, wid: str, m: int, n: int, k: int) -> None:
    w = Workload.model_validate(_load(CONFIGS / "workloads" / fname))
    assert (w.id, w.M, w.N, w.K) == (wid, m, n, k)


def test_unknown_keys_rejected() -> None:
    d = _load(CONFIGS / "arch.yaml")
    d["rahasia"] = 1
    with pytest.raises(ValidationError):
        ArchSpec.model_validate(d)
    w = _load(CONFIGS / "workloads" / "bert_ffn.yaml")
    w["zzz"] = 1
    with pytest.raises(ValidationError):
        Workload.model_validate(w)


def test_workload_rejects_nonpositive_dims() -> None:
    w = _load(CONFIGS / "workloads" / "bert_ffn.yaml")
    w["M"] = 0
    with pytest.raises(ValidationError):
        Workload.model_validate(w)
