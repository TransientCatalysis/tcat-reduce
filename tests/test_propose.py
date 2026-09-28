"""Reading flat directions into moves: the table, its edge cases, and its refusals."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tcat_reduce import network, propose

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
PARENT = SPECS / "model-spec-co-ox-reversible-full.json"

pytestmark = pytest.mark.skipif(not PARENT.exists(), reason="spec examples not generated")


def _parent():
    return json.loads(PARENT.read_text("utf-8"))


def _keys(candidates):
    return [c.key for c in candidates]


def test_a_same_sign_forward_reverse_flat_direction_proposes_equilibrate():
    found, extra = propose.proposals_for_loadings(_parent(), {"k3": 1.0, "k_3": 0.97}, {})
    assert _keys(found) == [("equilibrate", (3,))] and extra == []
    found, extra = propose.proposals_for_loadings(_parent(), {"k3": -0.6, "k_3": -1.0}, {})
    assert _keys(found) == [("equilibrate", (3,))]


def test_an_opposite_sign_pair_is_recorded_as_an_unsupported_limit():
    found, extra = propose.proposals_for_loadings(_parent(), {"k3": 1.0, "k_3": -0.9}, {})
    assert found == [] and len(extra) == 1 and "ratio" in extra[0]["limit"]


def test_a_reverse_only_loading_is_recorded_not_proposed_because_it_breaks_closure():
    """k_-i -> 0 sets K_i -> inf for one step alone; off by default (PI, 2026-09-28)."""
    found, extra = propose.proposals_for_loadings(_parent(), {"k_2": 1.0}, {})
    assert found == [] and "thermodynamic closure" in extra[0]["limit"]
    found, extra = propose.proposals_for_loadings(_parent(), {"k_2": 1.0, "k2": 0.3}, {})
    assert found == [] and "k_2 -> 0" in extra[0]["limit"]


def test_irreversible_can_be_switched_on_deliberately(monkeypatch):
    monkeypatch.setattr(propose, "PROPOSE_IRREVERSIBLE", True)
    found, extra = propose.proposals_for_loadings(_parent(), {"k_2": 1.0}, {})
    assert _keys(found) == [("irreversible", (2,))] and extra == []


def test_a_forward_only_loading_with_a_qss_partner_proposes_merge_else_records_an_unsupported_limit():
    # In the parent S5 is reversible: k5 alone is "remove step 5", not a move.
    found, extra = propose.proposals_for_loadings(_parent(), {"k5": 1.0}, {})
    assert found == [] and "remove step 5" in extra[0]["limit"]
    # Once S5 is irreversible, CO2* is quasi-steady between S4 and S5: merge.
    doc = network.make_irreversible(_parent(), 5).document
    found, extra = propose.proposals_for_loadings(doc, {"k5": 1.0}, {})
    assert _keys(found) == [("merge", (4, 5))] and extra == []


def test_a_constrained_or_equilibrated_step_is_never_proposed():
    doc = network.equilibrate(_parent(), 1).document
    found, extra = propose.proposals_for_loadings(doc, {"K1": 1.0}, {})
    assert found == [] and "equilibrated" in extra[0]["limit"]
    closure = SPECS / "model-spec-co-ox-reversible.json"
    if closure.exists():
        doc = json.loads(closure.read_text("utf-8"))
        found, extra = propose.proposals_for_loadings(doc, {"k4": 1.0}, {})
        assert found == [] and "thermodynamic_closure" in extra[0]["limit"]


def test_one_direction_can_propose_several_moves_and_the_scale_is_ignored(monkeypatch):
    monkeypatch.setattr(propose, "PROPOSE_IRREVERSIBLE", True)
    found, _ = propose.proposals_for_loadings(
        _parent(), {"log10_k1": 0.9, "log10_k_1": 1.0, "log10_k_2": 0.8, "log10_scale": 0.5}, {})
    assert _keys(found) == [("equilibrate", (1,)), ("irreversible", (2,))]


def test_candidates_from_report_reads_the_flattest_direction_first_and_deduplicates():
    report = {"runs": [
        {"label": "a", "geometry": {"flat_directions": [{"k_2": 1.0}, {"k3": 1.0, "k_3": 0.9}]}},
        {"label": "b", "geometry": {"flat_directions": [{"k3": 0.8, "k_3": 1.0}]}},
    ]}
    ensemble = {"identifiability": {"not_identifiable": ["log10_k_5", "log10_k_2"]}}
    found, extra = propose.candidates_from_report(_parent(), report, ensemble)
    assert _keys(found) == [("equilibrate", (3,))]
    assert found[0].proposed_from == {"kind": "flat_direction", "run": "a", "index": 1,
                                      "loadings": {"forward": 1.0, "reverse": 0.9}}
    # the lone reverses are recorded, once per source, never proposed
    assert {u["step"] for u in extra} == {2, 5} and all("closure" in u["limit"] for u in extra)


def test_the_candidate_cap_is_the_methods_constant():
    report = {"runs": [{"label": "a", "geometry": {"flat_directions": [
        {f"k{i}": 1.0, f"k_{i}": 1.0} for i in range(1, 6)]}}]}
    found, _ = propose.candidates_from_report(_parent(), report)
    assert len(found) == propose.MAX_CANDIDATES == 4
    found, _ = propose.candidates_from_report(_parent(), report, max_candidates=2)
    assert len(found) == 2


def test_an_opposite_sign_loading_on_an_equilibrium_constant_and_its_consumers_rate_proposes_lump():
    doc = network.equilibrate(_parent(), 4).document
    doc = network.make_irreversible(doc, 5).document
    found, extra = propose.proposals_for_loadings(doc, {"K4": -1.0, "k5": 0.99}, {})
    assert _keys(found) == [("lump", (4, 5))] and extra == []
    # Same sign is the ratio, not the product: no lump, and each step is read on its own.
    found, extra = propose.proposals_for_loadings(doc, {"K4": 1.0, "k5": 0.99}, {})
    assert ("lump", (4, 5)) not in _keys(found)


def test_same_sign_loading_on_an_intermediates_consumers_proposes_qss():
    doc = network.make_irreversible(_parent(), 5).document
    found, extra = propose.proposals_for_loadings(doc, {"k5": 1.0, "k_4": 0.9}, {})
    assert _keys(found) == [("qss", (4, 5))] and found[0].proposed_from["species"] == "CO2*"
    # Opposite signs are not the fast-intermediate limit: read step by step instead.
    found, _ = propose.proposals_for_loadings(doc, {"k5": 1.0, "k_4": -0.9}, {})
    assert ("qss", (4, 5)) not in _keys(found)
