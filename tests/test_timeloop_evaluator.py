"""Tes M4: adaptor `TimeloopEvaluator` (brief §4-§5).

Yang disuntikkan hanya PROSES `docker exec` (pengganti `subprocess.run`): ia memeriksa bahwa
adaptor menulis YAML yang sama dengan masukan kasus smoke, lalu menyajikan `result.json` dan
stats ASLI hasil Timeloop untuk kasus itu. Seluruh logika adaptor (energi, latensi, penolakan)
adalah kode produksi.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import pytest

from cfbo.contracts import ArchSpec, DesignConfig, Workload
from cfbo.evaluators.timeloop import DockerRunner, TimeloopEvaluator, TimeloopRunError

FIX = Path(__file__).parent / "fixtures" / "timeloop_smoke"
CASES = {c["name"]: c for c in json.loads((FIX / "manifest.json").read_text())["cases"]}
YAMLS = ("arch.yaml", "map.yaml", "prob.yaml")


def _case_name_for(case_dir: Path) -> str:
    """Kasus smoke yang YAML-nya sama persis dengan yang ditulis adaptor."""
    for name in CASES:
        if all((case_dir / y).read_text() == (FIX / name / y).read_text() for y in YAMLS):
            return name
    raise AssertionError(
        f"YAML yang ditulis adaptor tidak cocok dengan kasus smoke mana pun: {case_dir}"
    )


class FakeDocker:
    """Pengganti `subprocess.run` untuk `docker exec <ctr> python3 <worker> <case>`."""

    def __init__(self, host_root: Path, container_root: str, *, mode: str = "ok") -> None:
        self.host_root, self.container_root, self.mode = host_root, container_root, mode
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        self.calls.append(cmd)
        assert cmd[:2] == ["docker", "exec"] and cmd[3] == "python3"
        case_c = cmd[-1]
        assert case_c.startswith(self.container_root + "/")
        case = self.host_root / case_c.removeprefix(self.container_root + "/")
        if self.mode == "infra":
            return subprocess.CompletedProcess(cmd, 1, "", "Error: No such container: tl")
        if self.mode == "rejected":
            (case / "result.json").write_text(
                json.dumps({"status": "error", "error": "Traceback...\nMapping failed: demo"})
            )
            return subprocess.CompletedProcess(cmd, 1, "", "")
        name = _case_name_for(case)
        (case / "out").mkdir(exist_ok=True)
        (case / "result.json").write_text((FIX / name / "result.json").read_text())
        (case / "out" / "timeloop-model.stats.txt").write_text(
            (FIX / name / "stats.txt").read_text()
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")


@pytest.fixture
def docker(tmp_path: Path) -> FakeDocker:
    return FakeDocker(tmp_path, "/home/workspace/cfbo_eval")


def make(workload: Workload, arch: ArchSpec, tmp_path: Path, docker: FakeDocker, **kw: Any):
    runner = DockerRunner(
        container="tl",
        host_root=tmp_path,
        container_root="/home/workspace/cfbo_eval",
        worker="/home/workspace/cfbo_eval/timeloop_worker.py",
        run=docker,
    )
    return TimeloopEvaluator(workload, arch, runner=runner, image_tag="test", **kw)


def cfg(name: str, **over: Any) -> DesignConfig:
    return DesignConfig(**{**CASES[name]["config"], **over})


def test_name_carries_image_tag(resnet, arch, tmp_path, docker) -> None:
    assert make(resnet, arch, tmp_path, docker).name == "timeloop@test"


def test_optimum_energy_has_4b_output_correction_and_compute_bound_latency(
    resnet, arch, tmp_path, docker
) -> None:
    r = make(resnet, arch, tmp_path, docker).evaluate(cfg("case_00_opt"))
    assert r.valid, r.diagnostics
    # Timeloop 1 B: 391,016 uJ. Koreksi output 4 B di GlobalBuffer dan MainMemory:
    # 3 x (100352 x 3,86 pJ + 100352 x 64 pJ) = 20,43 uJ -> 411,45 uJ. RF tidak dikalikan.
    assert r.energy_uj == pytest.approx(411.4, abs=0.1)
    # GB 4,42 MB / 128 = 34.528 dan DRAM 1,452 MB / 16 = 90.752 < compute 129.024
    assert r.latency_cycles == 129024
    assert r.area_mm2 == pytest.approx(1.82528)  # area dari ConstraintChecker (semua backend sama)
    assert r.backend == "timeloop@test"
    assert r.edp == pytest.approx(r.energy_uj * 129024)


def test_k_innermost_is_compute_bound(resnet, arch, tmp_path, docker) -> None:
    r = make(resnet, arch, tmp_path, docker).evaluate(cfg("case_mix_MNK"))
    assert r.valid, r.diagnostics
    assert r.energy_uj == pytest.approx(907.6, abs=0.2)
    assert r.latency_cycles == 1806336  # GB 16,7 MB/128 = 130.816 dan DRAM 5,05 MB/16 < compute


def test_sram_bandwidth_bound_when_outputs_move_between_levels(
    resnet, arch, tmp_path, docker
) -> None:
    r = make(resnet, arch, tmp_path, docker).evaluate(cfg("case_mix_KMN"))
    assert r.valid, r.diagnostics
    assert r.energy_uj == pytest.approx(1936.0, abs=0.5)
    # akses GlobalBuffer: 3.096.576 + 4.515.840 + 4 x 115.806.208 = 470.837.248 B; / 128 B/siklus
    assert r.latency_cycles == pytest.approx(470_837_248 / 128)
    assert r.latency_cycles > 1806336  # Timeloop murni (tanpa batas bandwidth) tak melihat ini


def test_bandwidth_term_can_be_disabled_and_reports_timeloop_cycles(
    resnet, arch, tmp_path, docker
) -> None:
    ev = make(resnet, arch, tmp_path, docker, bandwidth_bound=False)
    assert ev.evaluate(cfg("case_mix_KMN")).latency_cycles == 1806336


def test_invalid_config_never_reaches_docker(resnet, arch, tmp_path, docker) -> None:
    bad = cfg("case_00_opt", tm2=15)  # TM=30 tidak membagi 784; L1/L2/area tetap lolos
    r = make(resnet, arch, tmp_path, docker).evaluate(bad)
    assert not r.valid and docker.calls == []
    assert [d.code for d in r.diagnostics] == ["FACTOR_DIVISIBILITY_ERROR"]


def test_worker_error_aborts_instead_of_becoming_a_rejection(resnet, arch, tmp_path) -> None:
    d = FakeDocker(tmp_path, "/home/workspace/cfbo_eval", mode="rejected")
    with pytest.raises(TimeloopRunError, match="Mapping failed: demo"):
        make(resnet, arch, tmp_path, d).evaluate(cfg("case_00_opt"))


def test_infrastructure_failure_is_not_swallowed(resnet, arch, tmp_path) -> None:
    d = FakeDocker(tmp_path, "/home/workspace/cfbo_eval", mode="infra")
    with pytest.raises(TimeloopRunError, match="No such container"):
        make(resnet, arch, tmp_path, d).evaluate(cfg("case_00_opt"))


def test_command_uses_container_path_of_case_dir(resnet, arch, tmp_path, docker) -> None:
    make(resnet, arch, tmp_path, docker).evaluate(cfg("case_00_opt"))
    (cmd,) = docker.calls
    h = "resnet50_conv3x_" + cfg("case_00_opt").config_hash()[:16]
    assert cmd == [
        "docker", "exec", "tl", "python3",
        "/home/workspace/cfbo_eval/timeloop_worker.py",
        f"/home/workspace/cfbo_eval/{h}",
    ]  # fmt: skip
    assert (tmp_path / h / "arch.yaml").is_file()


def test_default_constructor_needs_environment(resnet, arch, monkeypatch) -> None:
    for k in ("CFBO_TIMELOOP_CONTAINER", "CFBO_TIMELOOP_HOST_DIR", "CFBO_TIMELOOP_CONTAINER_DIR"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(TimeloopRunError, match="CFBO_TIMELOOP_CONTAINER"):
        TimeloopEvaluator(resnet, arch)


def test_default_constructor_reads_environment(resnet, arch, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("CFBO_TIMELOOP_CONTAINER", "tl")
    monkeypatch.setenv("CFBO_TIMELOOP_HOST_DIR", str(tmp_path))
    monkeypatch.setenv("CFBO_TIMELOOP_CONTAINER_DIR", "/home/workspace/cfbo_eval")
    monkeypatch.setenv("CFBO_TIMELOOP_IMAGE_TAG", "abc")
    assert TimeloopEvaluator(resnet, arch).name == "timeloop@abc"


@pytest.mark.parametrize("tag", [None, "", "   ", "unspecified"])
def test_image_tag_is_mandatory(resnet, arch, monkeypatch, tmp_path, docker, tag) -> None:
    if tag is None:
        monkeypatch.delenv("CFBO_TIMELOOP_IMAGE_TAG", raising=False)
    else:
        monkeypatch.setenv("CFBO_TIMELOOP_IMAGE_TAG", tag)
    runner = DockerRunner("tl", tmp_path, "/home/workspace/cfbo_eval", run=docker)
    with pytest.raises(TimeloopRunError, match="CFBO_TIMELOOP_IMAGE_TAG"):
        TimeloopEvaluator(resnet, arch, runner=runner)
