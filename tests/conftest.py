"""Fixture bersama: arsitektur dan workload dimuat dari configs/ (brief §3-5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from cfbo.contracts import ArchSpec, Workload

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    assert isinstance(data, dict)
    return data


@pytest.fixture(scope="session")
def arch() -> ArchSpec:
    return ArchSpec.model_validate(_load(CONFIGS / "arch.yaml"))


@pytest.fixture(scope="session")
def resnet() -> Workload:
    return Workload.model_validate(_load(CONFIGS / "workloads" / "resnet50_conv3x.yaml"))


@pytest.fixture(scope="session")
def bert() -> Workload:
    return Workload.model_validate(_load(CONFIGS / "workloads" / "bert_ffn.yaml"))
