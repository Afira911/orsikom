"""Tes M1: tests/fakes.py (FakeEvaluator, ScriptedClient)."""

from __future__ import annotations

import pytest

from cfbo.contracts import DesignConfig, EvalResult
from tests.fakes import FakeEvaluator, ScriptedClient


def _cfg(i: int) -> DesignConfig:
    return DesignConfig(
        tm1=i + 1, tn1=2, tk1=4, tm2=2, tn2=2, tk2=2,
        loop_order="MNK", px=8, py=8, b_l1=256, b_l2=64,
    )  # fmt: skip


def test_fake_evaluator_is_deterministic() -> None:
    ev = FakeEvaluator()
    assert ev.evaluate(_cfg(3)) == ev.evaluate(_cfg(3))
    assert FakeEvaluator().evaluate(_cfg(3)) == ev.evaluate(_cfg(3))


def test_fake_evaluator_mixes_valid_and_invalid_with_real_diagnostics() -> None:
    ev = FakeEvaluator()
    results = [ev.evaluate(_cfg(i)) for i in range(200)]
    assert all(isinstance(r, EvalResult) for r in results)
    valid = [r for r in results if r.valid]
    invalid = [r for r in results if not r.valid]
    assert 0.5 < len(valid) / len(results) < 0.95
    assert invalid
    for r in invalid:
        assert r.edp is None
        assert r.diagnostics
        d = r.diagnostics[0]
        assert d.required is not None and d.capacity is not None
        assert d.required > d.capacity
        total = sum(x.excess_ratio or 0 for x in r.diagnostics)
        assert r.violation_severity == pytest.approx(total)
    for r in valid:
        assert r.edp is not None and r.edp > 0
        assert r.diagnostics == []


def test_fake_evaluator_backend_name() -> None:
    assert FakeEvaluator().evaluate(_cfg(0)).backend == "fake"


def test_scripted_client_returns_in_order_and_records_calls() -> None:
    c = ScriptedClient(["a", "b"])
    r1 = c.complete("p1", 0.7)
    r2 = c.complete("p2", 0.7)
    assert (r1.text, r2.text) == ("a", "b")
    assert c.calls == [("p1", 0.7), ("p2", 0.7)]
    assert c.is_scripted is True


def test_scripted_client_fails_loudly_when_exhausted() -> None:
    c = ScriptedClient(["a"])
    c.complete("p", 0.7)
    with pytest.raises(RuntimeError):
        c.complete("p", 0.7)
