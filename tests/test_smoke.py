"""Tes smoke M0: kerangka paket `cfbo` sesuai BRIEF v3.0 §7 dapat di-import."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Modul/paket yang wajib ada menurut §7 ("Kode (`src/cfbo/`)").
EXPECTED_MODULES = [
    "cfbo",
    "cfbo.contracts",
    "cfbo.space",
    "cfbo.constraints",
    "cfbo.evaluators",
    "cfbo.evaluators.base",
    "cfbo.evaluators.analytical",
    "cfbo.evaluators.timeloop",
    "cfbo.llm",
    "cfbo.llm.client",
    "cfbo.llm.prompts",
    "cfbo.llm.parse",
    "cfbo.llm.agent",
    "cfbo.optimizers",
    "cfbo.optimizers.base",
    "cfbo.optimizers.random_search",
    "cfbo.optimizers.gp_bo",
    "cfbo.optimizers.llm_methods",
    "cfbo.store",
    "cfbo.runner",
    "cfbo.analysis",
    "cfbo.analysis.aggregate",
    "cfbo.analysis.metrics",
    "cfbo.analysis.stats",
    "cfbo.analysis.plots",
    "cfbo.cli",
]


@pytest.mark.parametrize("name", EXPECTED_MODULES)
def test_module_importable(name: str) -> None:
    assert importlib.import_module(name) is not None


def test_package_has_version() -> None:
    import cfbo

    assert isinstance(cfbo.__version__, str)
    assert cfbo.__version__


def test_cli_exposes_main() -> None:
    from cfbo import cli

    assert callable(cli.main)


@pytest.mark.parametrize(
    "relpath",
    [
        "BRIEF_CF-LLM-BO.md",
        "CLAUDE.md",
        "README.md",
        "pyproject.toml",
        ".gitignore",
        ".github/workflows/ci.yml",
        "configs",
        "scripts",
        "docs",
    ],
)
def test_repo_layout(relpath: str) -> None:
    assert (REPO_ROOT / relpath).exists(), f"{relpath} tidak ada"


def test_claude_md_is_copy_of_brief() -> None:
    brief = (REPO_ROOT / "BRIEF_CF-LLM-BO.md").read_text(encoding="utf-8")
    claude = (REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    assert brief == claude


def test_gitignore_rules() -> None:
    text = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "results/*" in text
    for keep in ("summary.csv", "stats.csv", "reference_optimum.json"):
        assert f"!results/{keep}" in text
    assert "__pycache__" in text
