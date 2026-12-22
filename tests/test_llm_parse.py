"""Tes llm/parse.py (M7): status jawaban LLM dan pesan umpan balik retry."""

from __future__ import annotations

import json
from typing import Any

import pytest

from cfbo.contracts import ArchSpec, Workload
from cfbo.llm.parse import parse_response
from cfbo.space import DesignSpace
from tests.llm_helpers import FACTORS_JSON, VALID_JSON

BASE: dict[str, Any] = json.loads(VALID_JSON[0])
ALL_KEYS = list(BASE)


@pytest.fixture
def space(resnet: Workload, arch: ArchSpec) -> DesignSpace:
    return DesignSpace(resnet, arch)


def _parse(space: DesignSpace, obj: Any, tried: frozenset[str] = frozenset()):
    text = obj if isinstance(obj, str) else json.dumps(obj)
    return parse_response(text, space, tried)


def _with(**over: Any) -> dict[str, Any]:
    return {**BASE, **over}


# ------------------------------------------------------------------------------------ ok
def test_ok_plain_json(space: DesignSpace) -> None:
    r = _parse(space, BASE)
    assert r.status == "ok" and r.detail == ""
    assert r.cfg is not None and r.cfg.to_json() == VALID_JSON[0]
    assert r.parsed == BASE


@pytest.mark.parametrize(
    "wrap",
    ["```json\n{}\n```", "```\n{}\n```", "  \n{}\n  ", "```JSON\n{}\n```\n"],
)
def test_ok_with_code_fence_or_whitespace(space: DesignSpace, wrap: str) -> None:
    r = _parse(space, wrap.format(json.dumps(BASE)))
    assert r.status == "ok" and r.cfg is not None


def test_key_order_does_not_matter(space: DesignSpace) -> None:
    shuffled = {k: BASE[k] for k in reversed(ALL_KEYS)}
    assert _parse(space, shuffled).status == "ok"


def test_factor_violation_is_not_out_of_domain(space: DesignSpace) -> None:
    """Brief v3.2: TM∤M tidak "di luar domain"; config tetap dievaluasi dan didiagnosis FACTORS."""
    r = _parse(space, FACTORS_JSON)
    assert r.status == "ok" and r.cfg is not None
    assert not space.contains(r.cfg)  # `contains` ketat menolaknya, parser memakai options_ok


# ------------------------------------------------------------------------------ json_error
@pytest.mark.parametrize(
    "text",
    [
        "",
        "   ",
        "I think tm1 should be 4.",
        "Here is my answer: " + json.dumps(BASE),
        json.dumps(BASE) + "\nHope this helps!",
        "{not json}",
        '{"tm1": 1,',
        json.dumps([BASE]),
        json.dumps("string"),
        "null",
        "42",
        "```json\n```",
    ],
)
def test_json_error(space: DesignSpace, text: str) -> None:
    r = _parse(space, text)
    assert r.status == "json_error" and r.cfg is None and r.detail
    assert "JSON" in r.detail


def test_missing_and_extra_keys_are_json_errors_naming_the_keys(space: DesignSpace) -> None:
    missing = {k: v for k, v in BASE.items() if k != "px"}
    r = _parse(space, missing)
    assert r.status == "json_error" and "px" in r.detail
    r = _parse(space, _with(bonus=1))
    assert r.status == "json_error" and "bonus" in r.detail


def test_json_error_keeps_parsed_object_for_the_log(space: DesignSpace) -> None:
    assert _parse(space, "{bad").parsed is None
    assert _parse(space, {k: v for k, v in BASE.items() if k != "px"}).parsed is not None


# --------------------------------------------------------------------------- out_of_domain
@pytest.mark.parametrize(
    "over",
    [
        {"loop_order": "XYZ"},
        {"loop_order": "mnk"},
        {"loop_order": 3},
        {"px": 3, "py": 5},
        {"px": 64, "py": 64},
        {"b_l1": 3000},
        {"b_l1": 0},
        {"b_l2": 48},
        {"tm1": 0},
        {"tn1": -2},
        {"tk2": 0},
        {"tm1": 4.0},
        {"tm1": 2.5},
        {"tn2": "4"},
        {"tk1": True},
        {"tm2": None},
        {"px": 16.0},
        {"b_l2": "64"},
    ],
)
def test_out_of_domain(space: DesignSpace, over: dict[str, Any]) -> None:
    r = _parse(space, _with(**over))
    assert r.status == "out_of_domain" and r.cfg is None and r.detail
    assert r.parsed == _with(**over)  # jawaban tetap dicatat di log


def test_out_of_domain_feedback_names_the_offending_field(space: DesignSpace) -> None:
    assert "loop_order" in _parse(space, _with(loop_order="XYZ")).detail
    assert "tm1" in _parse(space, _with(tm1=0)).detail
    assert "b_l1" in _parse(space, _with(b_l1=3000)).detail


# ----------------------------------------------------------------------------- duplicate
def test_duplicate_is_detected_against_tried(space: DesignSpace) -> None:
    cfg_hash = _parse(space, BASE).cfg.config_hash()  # type: ignore[union-attr]
    r = _parse(space, BASE, frozenset({cfg_hash}))
    assert r.status == "duplicate" and r.cfg is not None and r.detail
    assert _parse(space, BASE, frozenset({"x" * 64})).status == "ok"


def test_out_of_domain_takes_precedence_over_duplicate(space: DesignSpace) -> None:
    r = _parse(space, _with(loop_order="XYZ"), frozenset({"anything"}))
    assert r.status == "out_of_domain"


# ----------------------------------------------------------------------------- feedback
def test_feedback_never_leaks_diagnosis(space: DesignSpace) -> None:
    """Umpan balik retry sama untuk kedua lengan; tak boleh memuat informasi diagnosis."""
    cases = [
        _parse(space, "not json"),
        _parse(space, _with(loop_order="XYZ")),
        _parse(space, _with(tm1=0)),
        _parse(space, BASE, frozenset({_parse(space, BASE).cfg.config_hash()})),  # type: ignore
    ]
    for r in cases:
        low = r.detail.lower()
        for word in ("divid", "capacity", "overflow", "exceed", "excess", "required", "diagnos"):
            assert word not in low, (r.status, word)


def test_parse_is_pure_and_deterministic(space: DesignSpace) -> None:
    a = _parse(space, _with(px=3))
    b = _parse(space, _with(px=3))
    assert a == b


def test_parser_acceptance_matches_space_options_ok(space: DesignSpace) -> None:
    """Paritas: jawaban positif-bulat lolos parser <=> `options_ok` benar (penentu tunggal)."""
    import itertools

    arch = space.arch
    pairs = [list(p) for p in arch.pe_array_options] + [[3, 5], [64, 64], [1, 1]]
    l1 = [*arch.b_l1_options, 3000, 1]
    l2 = [*arch.b_l2_options, 48, 1]
    orders = [*arch.loop_orders, "XYZ", "mnk"]
    checked = 0
    for (px, py), b1, b2, order in itertools.product(pairs, l1, l2, orders):
        obj = _with(px=px, py=py, b_l1=b1, b_l2=b2, loop_order=order)
        res = _parse(space, obj)
        legal = (
            [px, py] in [list(p) for p in arch.pe_array_options]
            and b1 in arch.b_l1_options
            and b2 in arch.b_l2_options
            and order in arch.loop_orders
        )
        if res.cfg is not None:
            assert legal and space.options_ok(res.cfg)
        assert (res.status in ("ok", "duplicate")) == legal, obj
        checked += 1
    assert checked > 1000
