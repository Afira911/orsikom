"""Tes ExperimentConfig, YAML eksperimen, dan cfbo CLI (M5)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from cfbo.cli import main
from cfbo.contracts import ArchSpec, Evaluator, Workload
from cfbo.runner import ConfigError, ExperimentConfig, load_arch, load_experiment, load_workload
from cfbo.store import RunStore, validate_evals_rows
from tests.fakes import FakeEvaluator
from tests.newline_helpers import assert_lf_only, windows_newlines  # noqa: F401

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
ALL_METHODS = ["random", "vanilla_gp_bo", "llm_only", "llm_bo_nofb", "cf_llm_bo"]
SEEDS_10 = [42, 123, 2026, 7, 11, 101, 202, 303, 404, 505]


def _cfg_dict(**over: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "exp_id": "t1",
        "backend": "analytical_v2",
        "methods": ["random"],
        "workloads": ["resnet50_conv3x"],
        "seeds": [42],
        "budget": 8,
        "n_llm": 3,
        "vanilla_n_init": 5,
        "llm": {
            "provider": "gemini",
            "model": "gemini-3.5-flash",
            "temperature": 0.7,
            "thinking_level": "MEDIUM",
        },
        "gp": {"pool_size": 2000, "ei_xi": 0.01, "penalty_lambda": 1.5},
    }
    base.update(over)
    return base


def _write(tmp_path: Path, data: dict[str, Any], name: str = "exp.yaml") -> Path:
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def _fake_factory(backend: str, workload: Workload, arch: ArchSpec) -> Evaluator:
    return FakeEvaluator()


def _run(argv: list[str], **kw: Any) -> int:
    return main(argv, evaluator_factory=kw.pop("evaluator_factory", _fake_factory), **kw)


def _base_args(cmd: str, cfg: Path, results: Path) -> list[str]:
    return [cmd, "--config", str(cfg), "--configs-dir", str(CONFIGS), "--results-dir", str(results)]


# ------------------------------------------------------------------- ExperimentConfig
def test_experiment_config_parses_valid() -> None:
    cfg = ExperimentConfig.model_validate(_cfg_dict())
    assert cfg.exp_id == "t1" and cfg.budget == 8 and cfg.llm.model == "gemini-3.5-flash"
    assert cfg.gp.pool_size == 2000 and cfg.gp.penalty_lambda == 1.5


def test_experiment_config_rejects_unknown_keys() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(_cfg_dict(surprise=1))
    bad_llm = _cfg_dict()
    bad_llm["llm"]["api_key"] = "x"
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(bad_llm)
    bad_gp = _cfg_dict()
    bad_gp["gp"]["kernel"] = "rbf"
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(bad_gp)


@pytest.mark.parametrize(
    "key",
    ["exp_id", "backend", "methods", "workloads", "seeds", "budget", "n_llm", "vanilla_n_init",
     "llm", "gp"],
)  # fmt: skip
def test_experiment_config_every_key_required(key: str) -> None:
    data = _cfg_dict()
    del data[key]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(data)


@pytest.mark.parametrize(
    "over",
    [
        {"methods": ["annealing"]},
        {"methods": ["random", "random"]},
        {"methods": []},
        {"workloads": []},
        {"workloads": ["a", "a"]},
        {"seeds": []},
        {"seeds": [1, 1]},
        {"budget": 0},
        {"n_llm": -1},
        {"n_llm": 9},
        {"vanilla_n_init": 0},
        {"vanilla_n_init": 9},
        {"backend": "timeloop-fake"},
        {"exp_id": "../evil"},
        {"exp_id": ""},
        {"exp_id": "a/b"},
        {
            "llm": {
                "provider": "openai",
                "model": "m",
                "temperature": 0.7,
                "thinking_level": "MEDIUM",
            }
        },
        {
            "llm": {
                "provider": "gemini",
                "model": "m",
                "temperature": -1,
                "thinking_level": "MEDIUM",
            }
        },
        {"gp": {"pool_size": 0, "ei_xi": 0.01, "penalty_lambda": 1.5}},
        {"gp": {"pool_size": 2000, "ei_xi": -0.1, "penalty_lambda": 1.5}},
        {"gp": {"pool_size": 2000, "ei_xi": 0.01, "penalty_lambda": 0}},
    ],
)
def test_experiment_config_rejects_bad_values(over: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(_cfg_dict(**over))


def test_load_experiment_errors(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_experiment(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a list\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_experiment(bad)
    broken = tmp_path / "broken.yaml"
    broken.write_text("a: [unclosed\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_experiment(broken)


def test_load_arch_and_workload() -> None:
    arch = load_arch(CONFIGS / "arch.yaml")
    assert arch.pe_max == 1024
    assert load_workload(CONFIGS, "resnet50_conv3x").M == 784
    assert load_workload(CONFIGS, "bert_ffn").N == 3072
    with pytest.raises(ConfigError):
        load_workload(CONFIGS, "nope")
    with pytest.raises(ConfigError):
        load_workload(CONFIGS, "../arch")


# -------------------------------------------------------------------- YAML yang dikirim
@pytest.mark.parametrize(
    ("name", "exp_id", "workloads", "seeds", "budget", "n_llm", "init"),
    [
        ("sanity", "sanity", ["resnet50_conv3x"], [42], 15, 3, 5),
        ("pilot", "pilot-2", ["resnet50_conv3x", "bert_ffn"], [42, 123], 60, 20, 10),
        ("full", "full-1", ["resnet50_conv3x", "bert_ffn"], SEEDS_10, 60, 20, 10),
    ],
)
def test_shipped_experiment_yaml_matches_brief(
    name: str, exp_id: str, workloads: list[str], seeds: list[int], budget: int, n_llm: int,
    init: int,
) -> None:  # fmt: skip
    cfg = load_experiment(CONFIGS / "experiments" / f"{name}.yaml")
    assert cfg.exp_id == exp_id
    assert cfg.methods == ALL_METHODS
    assert cfg.workloads == workloads and cfg.seeds == seeds
    assert (cfg.budget, cfg.n_llm, cfg.vanilla_n_init) == (budget, n_llm, init)
    assert cfg.llm.provider == "gemini" and cfg.llm.model == "gemini-3.5-flash-lite"
    assert cfg.backend == "timeloop"
    assert cfg.llm.temperature == 0.7
    assert (cfg.gp.pool_size, cfg.gp.ei_xi, cfg.gp.penalty_lambda) == (2000, 0.01, 1.5)
    for w in workloads:
        load_workload(CONFIGS, w)  # file workload-nya ada


def test_probe_yaml_matches_brief() -> None:
    cfg = load_experiment(CONFIGS / "experiments" / "probe.yaml")
    assert cfg.exp_id == "probe-v36"
    assert cfg.methods == ["llm_bo_nofb", "cf_llm_bo"]
    assert cfg.workloads == ["resnet50_conv3x", "bert_ffn"] and cfg.seeds == [1]
    assert (cfg.budget, cfg.n_llm) == (20, 20)
    assert cfg.llm.model == "gemini-3.5-flash-lite" and cfg.backend == "timeloop"


def test_shipped_run_counts_match_brief() -> None:
    counts = {}
    for name in ("sanity", "pilot", "full"):
        cfg = load_experiment(CONFIGS / "experiments" / f"{name}.yaml")
        counts[name] = len(cfg.methods) * len(cfg.workloads) * len(cfg.seeds)
    assert counts == {"sanity": 5, "pilot": 20, "full": 100}
    full = load_experiment(CONFIGS / "experiments" / "full.yaml")
    assert 100 * full.budget == 6000


# ------------------------------------------------------------------------- CLI: run
def test_cli_runs_grid_and_writes_valid_results(tmp_path: Path, capsys) -> None:
    cfg = _write(tmp_path, _cfg_dict(workloads=["resnet50_conv3x", "bert_ffn"], seeds=[42, 123]))
    results = tmp_path / "results"
    assert _run(_base_args("sanity", cfg, results)) == 0
    dirs = sorted(p.relative_to(results).as_posix() for p in results.glob("t1/*/random/seed_*"))
    assert dirs == [
        "t1/bert_ffn/random/seed_123",
        "t1/bert_ffn/random/seed_42",
        "t1/resnet50_conv3x/random/seed_123",
        "t1/resnet50_conv3x/random/seed_42",
    ]
    for d in dirs:
        st = RunStore(results / d)
        rows = st.read_evals()
        assert len(rows) == 8
        validate_evals_rows(rows)
        meta = st.read_meta()
        assert meta["status"] == "completed" and meta["exp_id"] == "t1"
        assert meta["backend"] == "analytical_v2"
        assert meta["git_commit"] is None or isinstance(meta["git_commit"], str)
    out = capsys.readouterr().out
    assert "t1/resnet50_conv3x/random/seed_42" in out and "completed" in out


def test_cli_refuses_existing_results_without_resume(tmp_path: Path, capsys) -> None:
    cfg = _write(tmp_path, _cfg_dict())
    results = tmp_path / "results"
    assert _run(_base_args("sanity", cfg, results)) == 0
    run_dir = results / "t1/resnet50_conv3x/random/seed_42"
    before = (run_dir / "evals.csv").read_bytes()
    assert _run(_base_args("sanity", cfg, results)) == 2
    assert "resume" in capsys.readouterr().err.lower()
    assert (run_dir / "evals.csv").read_bytes() == before


def test_cli_resume_flag_completes_partial_run_and_skips_done(tmp_path: Path) -> None:
    class FailOnce(FakeEvaluator):
        calls = 0

        def evaluate(self, cfg):  # type: ignore[no-untyped-def]
            FailOnce.calls += 1
            if FailOnce.calls == 5:
                raise RuntimeError("network down")
            return super().evaluate(cfg)

    cfg = _write(tmp_path, _cfg_dict(seeds=[42, 123], budget=10))
    results = tmp_path / "results"
    code = _run(_base_args("sanity", cfg, results), evaluator_factory=lambda *a: FailOnce())
    assert code == 1  # run ke-1 aborted; run berikutnya tidak dimulai
    assert not (results / "t1/resnet50_conv3x/random/seed_123").exists()
    meta = RunStore(results / "t1/resnet50_conv3x/random/seed_42").read_meta()
    assert meta["status"] == "aborted" and "network down" in meta["abort_reason"]
    assert _run([*_base_args("sanity", cfg, results), "--resume"]) == 0
    for seed in (42, 123):
        st = RunStore(results / f"t1/resnet50_conv3x/random/seed_{seed}")
        assert st.read_meta()["status"] == "completed" and len(st.read_evals()) == 10


def test_cli_resume_equals_uninterrupted_run(tmp_path: Path) -> None:
    class FailAt(FakeEvaluator):
        def __init__(self) -> None:
            self.calls = 0

        def evaluate(self, cfg):  # type: ignore[no-untyped-def]
            self.calls += 1
            if self.calls == 7:
                raise RuntimeError("x")
            return super().evaluate(cfg)

    cfg = _write(tmp_path, _cfg_dict(budget=12))
    full, cut = tmp_path / "full", tmp_path / "cut"
    assert _run(_base_args("sanity", cfg, full)) == 0
    assert _run(_base_args("sanity", cfg, cut), evaluator_factory=lambda *a: FailAt()) == 1
    assert _run([*_base_args("sanity", cfg, cut), "--resume"]) == 0
    a = (full / "t1/resnet50_conv3x/random/seed_42/evals.csv").read_text()
    b = (cut / "t1/resnet50_conv3x/random/seed_42/evals.csv").read_text()
    # wall_time_s (kolom terakhir) memang bergantung jam; kolom lain harus identik.
    strip = lambda text: [line.rsplit(",", 1)[0] for line in text.splitlines()]  # noqa: E731
    assert strip(a) == strip(b)


def test_cli_missing_api_key_fails_before_creating_anything(
    tmp_path: Path, capsys, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    cfg = _write(tmp_path, _cfg_dict(methods=["random", "cf_llm_bo"]))
    results = tmp_path / "results"
    assert _run(_base_args("sanity", cfg, results)) == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err
    assert not results.exists()


def test_cli_missing_workload_file_fails_cleanly(tmp_path: Path, capsys) -> None:
    cfg = _write(tmp_path, _cfg_dict(workloads=["ghost"]))
    assert _run(_base_args("sanity", cfg, tmp_path / "results")) == 2
    assert "ghost" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


def test_cli_bad_config_file_fails_cleanly(tmp_path: Path, capsys) -> None:
    cfg = _write(tmp_path, _cfg_dict(surprise=1))
    assert _run(_base_args("sanity", cfg, tmp_path / "results")) == 2
    assert "surprise" in capsys.readouterr().err
    assert _run(_base_args("sanity", tmp_path / "nope.yaml", tmp_path / "results")) == 2


def test_cli_backend_factory_error_is_reported(tmp_path: Path, capsys) -> None:
    def boom(backend: str, workload: Workload, arch: ArchSpec) -> Evaluator:
        raise RuntimeError(f"backend {backend} belum tersedia")

    cfg = _write(tmp_path, _cfg_dict())
    assert _run(_base_args("sanity", cfg, tmp_path / "results"), evaluator_factory=boom) == 2
    assert "belum tersedia" in capsys.readouterr().err
    assert not (tmp_path / "results").exists()


# ----------------------------------------------------------------- CLI: provider scripted
@pytest.mark.parametrize("cmd", ["pilot", "full"])
def test_pilot_and_full_reject_scripted_provider(tmp_path: Path, capsys, cmd: str) -> None:
    data = _cfg_dict()
    data["llm"]["provider"] = "scripted"
    cfg = _write(tmp_path, data)
    results = tmp_path / "results"
    assert _run(_base_args(cmd, cfg, results)) == 2
    assert "scripted" in capsys.readouterr().err
    assert not results.exists()


def test_scripted_provider_allowed_in_sanity(tmp_path: Path) -> None:
    data = _cfg_dict()
    data["llm"]["provider"] = "scripted"
    cfg = _write(tmp_path, data)
    assert _run(_base_args("sanity", cfg, tmp_path / "results")) == 0


@pytest.mark.parametrize("cmd", ["pilot", "full"])
def test_pilot_and_full_run_with_gemini_provider(tmp_path: Path, cmd: str) -> None:
    cfg = _write(tmp_path, _cfg_dict())
    assert _run(_base_args(cmd, cfg, tmp_path / "results")) == 0


# ---------------------------------------------------------- CLI: subperintah milik peran lain
def test_aggregate_and_analyze_are_wired(tmp_path: Path, capsys) -> None:
    cfg = _write(tmp_path, _cfg_dict(seeds=[42, 123]))
    results = tmp_path / "results"
    assert main(_base_args("sanity", cfg, results)) == 0  # evaluator analitik asli
    common = ["--exp-id", "t1", "--results-dir", str(results), "--config", str(cfg)]
    assert _run(["aggregate", *common, "--strict"]) == 0
    assert (results / "t1" / "all_evals.csv").is_file()
    assert _run(["analyze", *common]) == 0
    assert (results / "t1" / "summary.csv").is_file()
    capsys.readouterr()
    assert _run(["aggregate", "--exp-id", "ghost", "--results-dir", str(results)]) == 2


def test_cli_without_subcommand_is_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        _run([])
    assert exc.value.code == 2


def test_cli_unknown_subcommand_is_usage_error() -> None:
    with pytest.raises(SystemExit) as exc:
        _run(["dance"])
    assert exc.value.code == 2


def test_experiment_dict_roundtrip_is_not_mutated() -> None:
    data = _cfg_dict()
    snapshot = copy.deepcopy(data)
    ExperimentConfig.model_validate(data)
    assert data == snapshot
    json.dumps(ExperimentConfig.model_validate(data).model_dump())


# ------------------------------------------------------------------ CLI: ref-optimum
class _RefStub:
    """Pengganti find_optimum/verify_optimum/optimum_record; mencatat argumen pemanggilan."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, cfg: Any, *, fail_on: str | None = None):
        import types

        from cfbo import cli as cli_module

        self.calls: list[tuple[str, Any]] = []
        res = types.SimpleNamespace(
            size=100, n_valid=10, edp=1e6, energy_uj=2.0, latency_cycles=3.0, area_mm2=1.5,
            n_at_optimum=1, config=cfg, wall_time_s=0.1, label="exact",
        )  # fmt: skip

        def find(w: Workload, arch: ArchSpec, *, chunk_size: int, progress: Any) -> Any:
            self.calls.append(("find", (w.id, chunk_size, progress)))
            return res

        def verify(w: Workload, arch: ArchSpec, result: Any, *, n_random: int, seed: int) -> Any:
            self.calls.append(("verify", (w.id, n_random, seed)))
            return types.SimpleNamespace(
                ok=w.id != fail_on, optimum_rel_error=0.0, vector_vs_scalar_max_rel_error=0.0,
                n_sampled_better_than_optimum=0, n_sampled_valid=5,
            )  # fmt: skip

        def record(result: Any, w: Workload, arch: ArchSpec, rep: Any) -> dict[str, Any]:
            return {"workload": w.id, "log10_edp": 6.0}

        monkeypatch.setattr(cli_module, "find_optimum", find)
        monkeypatch.setattr(cli_module, "verify_optimum", verify)
        monkeypatch.setattr(cli_module, "optimum_record", record)


@pytest.fixture
def ref_cfg(resnet: Workload, arch: ArchSpec) -> Any:
    import numpy as np

    from cfbo.space import DesignSpace

    return DesignSpace(resnet, arch).sample(np.random.default_rng(0))


def _ref_args(out: Path, *extra: str) -> list[str]:
    return ["ref-optimum", "--configs-dir", str(CONFIGS), "--out", str(out), *extra]


def test_ref_optimum_writes_records_for_both_workloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_cfg: Any, capsys
) -> None:
    stub = _RefStub(monkeypatch, ref_cfg)
    out = tmp_path / "deep" / "reference_optimum.json"
    assert _run(_ref_args(out)) == 0
    records = json.loads(out.read_text(encoding="utf-8"))
    assert [r["workload"] for r in records] == ["resnet50_conv3x", "bert_ffn"]
    text = capsys.readouterr().out
    assert "resnet50_conv3x" in text and "bert_ffn" in text and str(out) in text
    assert [c[0] for c in stub.calls] == ["find", "verify", "find", "verify"]


def test_ref_optimum_passes_options_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_cfg: Any
) -> None:
    stub = _RefStub(monkeypatch, ref_cfg)
    args = _ref_args(tmp_path / "o.json", "--n-verify", "7", "--seed", "3", "--chunk-size", "1024")
    assert _run([*args, "--workloads", "bert_ffn"]) == 0
    assert stub.calls == [("find", ("bert_ffn", 1024, None)), ("verify", ("bert_ffn", 7, 3))]


def test_ref_optimum_verification_failure_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_cfg: Any, capsys
) -> None:
    _RefStub(monkeypatch, ref_cfg, fail_on="bert_ffn")  # workload ke-2 gagal verifikasi
    out = tmp_path / "o.json"
    assert _run(_ref_args(out)) == 1
    assert "GAGAL" in capsys.readouterr().err
    assert not out.exists()  # semua-atau-tidak-sama-sekali, seperti scripts/ref_optimum.py


def test_ref_optimum_unknown_workload_is_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_cfg: Any, capsys
) -> None:
    stub = _RefStub(monkeypatch, ref_cfg)
    out = tmp_path / "o.json"
    assert _run(_ref_args(out, "--workloads", "ghost")) == 2
    assert "ghost" in capsys.readouterr().err
    assert stub.calls == [] and not out.exists()


def test_ref_optimum_missing_arch_is_usage_error(tmp_path: Path, capsys) -> None:
    args = ["ref-optimum", "--configs-dir", str(tmp_path), "--out", str(tmp_path / "o.json")]
    assert _run(args) == 2
    assert "arch.yaml" in capsys.readouterr().err


def test_cli_sanity_scripted_runs_all_five_methods(tmp_path: Path) -> None:
    data = _cfg_dict(methods=ALL_METHODS, budget=6, n_llm=3, vanilla_n_init=3)
    data["llm"]["provider"] = "scripted"
    cfg = _write(tmp_path, data)
    results = tmp_path / "results"
    assert _run(_base_args("sanity", cfg, results)) == 0
    assert len(list(results.glob("t1/*/*/seed_42/meta.json"))) == 5


@pytest.mark.usefixtures("windows_newlines")
def test_ref_optimum_json_uses_lf_line_endings_even_on_windows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ref_cfg: Any
) -> None:
    _RefStub(monkeypatch, ref_cfg)
    out = tmp_path / "reference_optimum.json"
    assert _run(_ref_args(out)) == 0
    assert_lf_only(out)
