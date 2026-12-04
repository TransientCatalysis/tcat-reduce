"""The reachability fixes of 2026-10-12 (PI decisions).

The guarded refit is one descent from the warm start, never a restart from the
scoring fit's end point; a reachable child that beats the parent beyond the
gate's margin means the parent is not an optimum; an infeasible winner is
checked against the child's in-box basin (`undetermined` when both pass); and an
infeasible limit carries a distance, not a bare `inf`.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from tcat_reduce import score


# ---- the infeasibility distance ------------------------------------------------


def test_the_distance_names_the_parameter_that_leaves_the_box_in_box_widths():
    # p0 = (3, 5) in the box [0, 1] x [0, 10]; the limit moves only the second
    # coordinate, so the first stays 2 box widths above its bound
    d = score._box_distance([3.0, 5.0], [[0.0], [1.0]], [0.0, 0.0], [1.0, 10.0], names=["a", "b"])
    assert d["computed"] and d["max_fraction_of_box"] == pytest.approx(2.0)
    assert d["violated"] == {"a": 2.0}


def test_a_point_the_limit_can_bring_inside_has_zero_distance():
    d = score._box_distance([5.0, 0.5], [[1.0], [0.0]], [0.0, 0.0], [1.0, 1.0], names=["a", "b"])
    assert d["computed"] and d["max_fraction_of_box"] == pytest.approx(0.0, abs=1e-9)
    assert d["violated"] == {}


def test_a_linear_constraint_violation_is_reported_separately():
    # x >= 2 cannot hold inside [0, 1]: the box is satisfied, the constraint is not
    d = score._box_distance([0.5], np.zeros((1, 0)), [0.0], [1.0],
                            ineq=(np.array([[1.0]]), np.array([2.0])), names=["a"])
    assert d["computed"] and d["constraint_violation"] == pytest.approx(1.5)


# ---- the parent is not an optimum -----------------------------------------------


def _scored(ratio, threshold=1.0127, reachable=True):
    sc = score.ScoredCandidate(rewrite=None)
    sc.ratio, sc.threshold = ratio, threshold
    sc.reachability = {"reachable": reachable}
    return sc


@pytest.mark.parametrize("ratio, expected", [
    (0.95, True),            # the probe's 0.983 and 0.891 children: beyond the margin
    (0.986, True),
    (0.9875, False),         # inside 1 - (1.0127 - 1) = 0.9873: indistinguishable from the parent
    (0.99999, False),        # the record run's accepted rung 2
    (1.004, False),
])
def test_a_reachable_child_beyond_the_gates_margin_below_the_parent_flags_it(ratio, expected):
    assert score.parent_not_optimal(_scored(ratio)) is expected


def test_an_unreachable_child_never_flags_the_parent():
    """It fits better OUTSIDE the parent's box: the parent's family does not hold it."""
    assert score.parent_not_optimal(_scored(0.87, reachable=False)) is False


# ---- no restart ----------------------------------------------------------------


def test_the_joint_guarded_refit_starts_from_the_warm_start_not_the_scored_point(monkeypatch):
    seen = {}
    model = types.SimpleNamespace(names=["a", "b"], n_params=2)

    def fake_fit(m, x0, **kw):
        seen["x0"], seen["kw"] = np.asarray(x0), kw
        return types.SimpleNamespace(theta=np.asarray(x0), rss=1.0, newton_residual_max=0.0)

    import tcat_fit.joint as joint
    import tcat_kinetics.thermo_model as tm
    monkeypatch.setattr(joint, "fit_joint", fake_fit)
    monkeypatch.setattr(tm, "build_from_spec", lambda *a, **k: model)
    monkeypatch.setattr(score.mech_mod, "from_document", lambda doc: types.SimpleNamespace(spec_id="c"))
    monkeypatch.setattr(score, "joint_residuals", lambda m, th: [np.ones(1)])
    sc = score.ScoredCandidate(rewrite=types.SimpleNamespace(document={}))
    sc.warm_start = [{"a": 1.0, "b": 2.0}]
    sc.results = [types.SimpleNamespace(theta=np.array([9.0, 9.0]))]     # the scored end point
    sc.threshold = 1.01
    ev = types.SimpleNamespace(runs=[], settings={"max_nfev": 600}, rss_total=1.0)
    score.refit_with_guards_joint(sc, ev)
    assert seen["x0"].tolist() == [1.0, 2.0]
    assert seen["kw"]["max_nfev"] == 600 and seen["kw"]["guards"] is True


def test_the_per_temperature_guarded_refit_seeds_from_the_warm_start(monkeypatch):
    seen = {}
    child = types.SimpleNamespace(constant_names=["k1", "k2"])

    def fake_campaign(ch, runs, **kw):
        seen["seeds"] = [s.tolist() for s in kw["seeds"]]
        # a certified result: the guarded refit now re-judges the verdict, which reads it
        return [types.SimpleNamespace(residual_sum_of_squares=1.0, newton_residual_max=0.0,
                                      label="run")], -2.0

    monkeypatch.setattr(score._fit, "fit_campaign", fake_campaign)
    monkeypatch.setattr(score.ScoredCandidate, "child", property(lambda self: child))
    sc = score.ScoredCandidate(rewrite=None)
    sc.warm_start = [{"k1": 1.0, "k2": 2.0}]
    sc.results = [types.SimpleNamespace(log10_k=np.array([9.0, 9.0]))]
    sc.log10_scale = 7.0
    ev = types.SimpleNamespace(runs=[None], settings={}, log10_scale=[-2.5], rss_total=1.0)
    score.refit_with_guards(sc, ev)
    assert seen["seeds"] == [[1.0, 2.0, -2.5]]


# ---- undetermined ---------------------------------------------------------------


def _probe(monkeypatch, *, in_ratio, out_ratio, in_reachable, cert=0.0):
    model = types.SimpleNamespace(names=["a"], lower=np.array([0.0]), upper=np.array([1.0]))
    import tcat_fit.joint as joint
    import tcat_kinetics.thermo_model as tm
    monkeypatch.setattr(tm, "build_from_spec", lambda *a, **k: types.SimpleNamespace(names=["a"]))
    monkeypatch.setattr(score.mech_mod, "from_document", lambda doc: types.SimpleNamespace(spec_id="c"))
    monkeypatch.setattr(score, "_furthest_in_box", lambda *a, **k: (1.0, np.array([1.0])))
    monkeypatch.setattr(joint, "warm_start_from_parent", lambda *a, **k: np.array([0.5]))
    monkeypatch.setattr(joint, "fit_joint", lambda *a, **k: types.SimpleNamespace(
        theta=np.array([0.5]), rss=in_ratio, newton_residual_max=cert))
    monkeypatch.setattr(score, "joint_residuals", lambda m, th: [np.array([np.sqrt(in_ratio)])])
    monkeypatch.setattr(score, "reachability", lambda *a, **k: {"reachable": in_reachable, "ratio": 1.0})
    sc = score.ScoredCandidate(rewrite=types.SimpleNamespace(document={}))
    sc.ratio, sc.threshold = out_ratio, 1.0127
    ev = types.SimpleNamespace(model=model, theta=np.array([0.5]), runs=[],
                               settings={"max_nfev": 600}, rss_total=1.0)
    return score.in_box_probe(sc, ev, {"a": 1.0})


def test_an_in_box_child_that_passes_beside_a_better_out_of_box_one_is_undetermined(monkeypatch):
    pr = _probe(monkeypatch, in_ratio=0.99999, out_ratio=0.8737, in_reachable=True)
    assert pr["verdict"] == "undetermined"
    assert pr["in_box"]["reachable"] and pr["in_box"]["ratio"] == pytest.approx(0.99999)
    assert pr["out_of_box_ratio"] == pytest.approx(0.8737)


@pytest.mark.parametrize("in_ratio, in_reachable", [(1.05, True), (0.99999, False)])
def test_an_in_box_child_that_fails_the_gate_or_is_unreachable_leaves_it_unreachable(
        monkeypatch, in_ratio, in_reachable):
    pr = _probe(monkeypatch, in_ratio=in_ratio, out_ratio=0.8737, in_reachable=in_reachable)
    assert pr["verdict"] == "unreachable"
