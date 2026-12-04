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
        # a closure-constrained step's reverse is derived, so its forward alone is
        # its speed: unresolved -> equilibrate with K fixed by closure (2026-09-28)
        found, extra = propose.proposals_for_loadings(doc, {"k4": 1.0}, {})
        assert _keys(found) == [("equilibrate", (4,))] and extra == []


def test_one_direction_can_propose_several_moves_and_the_scale_is_ignored():
    doc = network.make_irreversible(_parent(), 5).document
    found, extra = propose.proposals_for_loadings(
        doc, {"log10_k1": 0.9, "log10_k_1": 1.0, "log10_k5": 1.0, "log10_k_4": 0.9, "log10_scale": 0.5}, {})
    assert _keys(found) == [("qss", (4, 5)), ("equilibrate", (1,))] and extra == []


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


# ------------------------------------ the direction-sensitivity reading


class _Evidence:
    """A stub with the two things the proposer reads: the parameter names and
    the Jacobians at the optimum."""

    def __init__(self, names, jacobians):
        self.parameter_names = list(names)
        self._j = list(jacobians)

    def jacobians(self):
        return self._j


def _irreversible_45():
    return network.make_irreversible(network.make_irreversible(_parent(), 4).document, 5).document


def _jacobian_with_null(names, null_directions, seed=0):
    """A Jacobian whose null space is exactly the given directions (by name)."""
    import numpy as np

    rng = np.random.default_rng(seed)
    n = len(names)
    basis = []
    for d in null_directions:
        v = np.zeros(n)
        for name, w in d.items():
            v[names.index(name)] = w
        basis.append(v / np.linalg.norm(v))
    q, _ = np.linalg.qr(np.column_stack(basis)) if basis else (np.zeros((n, 0)), None)
    proj = np.eye(n) - q @ q.T
    return rng.normal(size=(60, n)) @ proj


def test_every_grammar_move_is_enumerated_with_its_direction_in_the_right_vocabulary():
    from tcat_reduce.propose import enumerate_moves

    keys = {m.key: m.direction for m in enumerate_moves(_parent())}
    assert keys[("equilibrate", (2,))] == {"k2": 1.0, "k_2": 1.0}
    # the Briggs-Haldane limit of CO2* is written as vanish(CO2*), which composes
    # with later species limits; the same direction, so qss(4,5) is not repeated
    assert keys[("vanish", ("CO2*",))] == {"k5": 1.0, "k_4": 1.0}
    assert ("qss", (4, 5)) not in keys
    keys = {m.key: m.direction for m in enumerate_moves(_irreversible_45())}
    assert keys[("merge", (4, 5))] == {"k5": 1.0}
    assert ("equilibrate", (4,)) not in keys and ("equilibrate", (5,)) not in keys


def test_a_null_direction_on_a_consumers_forward_constant_proposes_the_fast_limit_not_removal():
    """The 2026-09-29 misreading: a lone forward loading is a direction whose
    sign is arbitrary; the physical limit is k -> inf (the step instantaneous,
    its intermediate quasi-steady), never k -> 0."""
    from tcat_reduce.propose import candidates_from_evidence

    doc = _irreversible_45()
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k5", "log10_scale"]
    ev = _Evidence(names, [_jacobian_with_null(names, [{"k5": 1.0}])])
    candidates, ranking, _un = candidates_from_evidence(doc, ev)
    assert candidates and candidates[0].key == ("merge", (4, 5))
    assert candidates[0].proposed_from["kind"] == "direction_sensitivity"
    assert candidates[0].proposed_from["sensitivity"] < 1e-8
    assert ranking[0]["move"] == "merge" and ranking[0]["proposed"]
    assert all(not r["proposed"] for r in ranking[1:])       # nothing else is flat
    assert {(r["move"], tuple(r["steps"])) for r in ranking} >= {("equilibrate", (1,)), ("equilibrate", (2,)), ("equilibrate", (3,)), ("merge", (4, 5))}


def test_a_co_moving_forward_reverse_null_direction_proposes_that_steps_equilibration_first():
    from tcat_reduce.propose import candidates_from_evidence

    doc = _parent()
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k_4", "k5", "k_5", "log10_scale"]
    ev = _Evidence(names, [_jacobian_with_null(names, [{"k2": 1.0, "k_2": 1.0}])])
    candidates, ranking, _un = candidates_from_evidence(doc, ev)
    assert candidates[0].key == ("equilibrate", (2,))
    assert ranking[1]["sensitivity"] > 0.05 and not ranking[1]["proposed"]


def test_the_reading_is_rotation_invariant_over_a_multidimensional_null_space():
    """Two null directions, and their SVD basis is any rotation of them: the
    proposer's answer must not depend on which rotation."""
    import numpy as np
    from tcat_reduce.propose import candidates_from_evidence

    doc = _irreversible_45()
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k5", "log10_scale"]
    # null space spanned by e_k5 and (e_k2 + e_k_2), presented in a rotated basis
    a = np.zeros(9); a[names.index("k5")] = 1.0
    b = np.zeros(9); b[names.index("k2")] = 1.0; b[names.index("k_2")] = 1.0; b /= np.linalg.norm(b)
    rot = [{n: float(w) for n, w in zip(names, 0.6 * a + 0.8 * b) if w},
           {n: float(w) for n, w in zip(names, 0.8 * a - 0.6 * b) if w}]
    ev = _Evidence(names, [_jacobian_with_null(names, rot)])
    candidates, _ranking, _un = candidates_from_evidence(doc, ev)
    assert {c.key for c in candidates} == {("merge", (4, 5)), ("equilibrate", (2,))}


def test_a_direction_touching_an_undifferentiable_column_is_unscorable_not_proposed():
    import numpy as np
    from tcat_reduce.propose import candidates_from_evidence

    doc = _irreversible_45()
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k5", "log10_scale"]
    j = _jacobian_with_null(names, [{"k5": 1.0}])
    j[:, names.index("k5")] = np.nan
    candidates, ranking, _un = candidates_from_evidence(doc, ev := _Evidence(names, [j]))
    row = next(r for r in ranking if (r["move"], tuple(r["steps"])) == ("merge", (4, 5)))
    assert np.isnan(row["sensitivity"]) and not row["proposed"]
    assert row["rank"] == len(ranking) - 1                    # unscorable sorts last
    assert all(c.key != ("merge", (4, 5)) for c in candidates)


def test_when_nothing_is_flat_the_least_sensitive_move_is_still_proposed_and_the_ranking_says_so():
    import numpy as np
    from tcat_reduce.propose import candidates_from_evidence

    doc = _irreversible_45()
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k5", "log10_scale"]
    ev = _Evidence(names, [np.random.default_rng(3).normal(size=(60, 9))])
    candidates, ranking, _un = candidates_from_evidence(doc, ev)
    assert len(candidates) == 1 and candidates[0].key == (ranking[0]["move"], tuple(ranking[0]["steps"]))
    assert not any(r["proposed"] for r in ranking)


def test_the_candidate_cap_is_the_methods_constant():
    from tcat_reduce.propose import candidates_from_evidence

    doc = _parent()
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k_4", "k5", "k_5", "log10_scale"]
    null = [{f"k{i}": 1.0, f"k_{i}": 1.0} for i in range(1, 6)]
    ev = _Evidence(names, [_jacobian_with_null(names, null)])
    found, ranking, _ = candidates_from_evidence(doc, ev)
    assert len(found) == propose.MAX_CANDIDATES == 4 and sum(r["proposed"] for r in ranking) >= 5
    found, _, _ = candidates_from_evidence(doc, ev, max_candidates=2)
    assert len(found) == 2


def test_a_flat_direction_no_move_covers_is_reported_as_unexplained():
    """Two opposite-sign ratio changes (K1 up, K2 down at fixed speeds): no
    limit of the grammar points there, so the report names it, with the
    loadings reading of what it would have meant."""
    from tcat_reduce.propose import candidates_from_evidence

    doc = _irreversible_45()
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k5", "log10_scale"]
    ev = _Evidence(names, [_jacobian_with_null(names, [{"k5": 1.0}])])
    report = {"runs": [{"label": "r", "geometry": {"flat_directions": [
        {"k1": 1.0, "k_1": -1.0, "k2": -1.0, "k_2": 1.0},   # no move: cos <= 0.36 to every one
        {"k1": 0.9, "k2": 1.0, "k3": 0.95},                 # the saturated surface: vanish(*)
        {"k5": 1.0}]}}]}
    _c, _r, unexplained = candidates_from_evidence(doc, ev, report)
    assert [u["index"] for u in unexplained] == [0]
    assert unexplained[0]["cosine"] < 0.5 and unexplained[0]["reading"]


def test_the_joint_vocabulary_moves_a_steps_speed_through_its_prefactor():
    import json
    from pathlib import Path
    from tcat_reduce.propose import enumerate_moves

    thermo = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples" / "model-spec-co-ox-thermo.json"
    if not thermo.exists():
        pytest.skip("thermo example not generated")
    doc = json.loads(thermo.read_text("utf-8"))
    keys = {m.key: m.direction for m in enumerate_moves(doc)}
    eq = keys[("equilibrate", (2,))]
    assert len(eq) == 1 and next(iter(eq)).endswith("_k2")
    assert ("lump", (4, 5)) not in keys


def test_the_saturated_surface_null_direction_proposes_the_vacancy_limit():
    """The saturated-surface finding: after merge(4,5) the exact null direction is
    k1 + k2 + k3 (every site-consuming term faster, the vacancy smaller)."""
    from tcat_reduce.propose import candidates_from_evidence

    doc = network.apply(_irreversible_45(), "merge", (4, 5)).document
    names = ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "log10_scale"]
    ev = _Evidence(names, [_jacobian_with_null(names, [{"k1": 1.0, "k2": 1.0, "k3": 1.0},
                                                        {"k_3": 2.0, "k4": 1.0}])])
    candidates, ranking, _ = candidates_from_evidence(doc, ev)
    assert {c.key for c in candidates} == {("vanish", ("*",)), ("vanish", ("O*",))}
    assert all(r["sensitivity"] > 0.05 for r in ranking if r["move"] != "vanish"
               or r["steps"] not in (["*"], ["O*"]))


def test_moves_the_data_cannot_see_at_all_are_tied_and_a_species_limit_wins_the_tie():
    """equilibrate(5) at 1.5e-14 against vanish(CO2*) at 2.3e-14 is a float-floor
    difference, and taking the equilibration ended the joint ladder (2026-09-30)."""
    from tcat_reduce.propose import winner_key
    tied = [("equilibrate", 1.5e-14, 1.0), ("vanish", 2.3e-14, 1.0001)]
    assert min(tied, key=lambda t: winner_key(*t))[0] == "vanish"
    # a SEEN difference is not a tie: the less sensitive move still wins
    seen = [("equilibrate", 1e-6, 1.0), ("vanish", 1e-3, 0.99)]
    assert min(seen, key=lambda t: winner_key(*t))[0] == "equilibrate"


def test_the_furthest_point_in_the_box_along_a_limit_uses_the_free_directions():
    """Reachability's programme: push along d as far as the box allows, with the
    limit's other removed directions free. A point outside the box in a coordinate
    only the free direction moves is rescued by it; without it, nothing is feasible."""
    import numpy as np
    from tcat_reduce.score import _furthest_in_box
    lo, hi = np.array([0.0, 0.0]), np.array([10.0, 1.0])
    t, point = _furthest_in_box(np.array([2.0, 5.0]), np.array([1.0, 0.0]), lo, hi)
    assert t is None                                        # coordinate 2 is out, d cannot move it
    t, point = _furthest_in_box(np.array([2.0, 5.0]), np.array([1.0, 0.0]), lo, hi, [np.array([0.0, 1.0])])
    assert t == pytest.approx(8.0) and point[0] == pytest.approx(10.0) and 0.0 <= point[1] <= 1.0


def test_the_furthest_point_respects_the_parents_linear_constraints():
    """A reverse-barrier-like row x0 - x1 >= 0 caps how far the limit can push x0."""
    import numpy as np
    from tcat_reduce.score import _furthest_in_box
    lo, hi = np.array([0.0, 0.0]), np.array([10.0, 10.0])
    t, _p = _furthest_in_box(np.array([1.0, 3.0]), np.array([0.0, 1.0]), lo, hi,
                             ineq=(np.array([[1.0, -1.0]]), np.array([0.0])))
    assert t == pytest.approx(-2.0)          # feasible only BACK along the line (x1 <= x0 = 1)
    t, _p = _furthest_in_box(np.array([1.0, 3.0]), np.array([1.0, 0.0]), np.array([0.0, 0.0]),
                             np.array([2.0, 10.0]), ineq=(np.array([[1.0, -1.0]]), np.array([0.0])))
    assert t is None                         # x0 capped at 2 < x1 = 3: nowhere on the line
    t, p = _furthest_in_box(np.array([5.0, 1.0]), np.array([0.0, 1.0]), lo, hi,
                            ineq=(np.array([[1.0, -1.0]]), np.array([0.0])))
    assert t == pytest.approx(4.0) and p[1] == pytest.approx(5.0)
