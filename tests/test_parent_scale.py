"""A child is refitted under the PARENT's scale policy.

Since tcat-fit's `scale` parameter landed (`fitted | physical | <value>`), a parent
fitted with the scale held was refitted by the ladder with the scale FREE: the
child then fits better or worse than the parent for a reason that is not the limit
being tested, and the gate judges the wrong thing. The policy is read from the
parent's provenance (`settings`) and passed to every refit.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from tcat_reduce import score


def _result(rss=1.0):
    return types.SimpleNamespace(residual_sum_of_squares=rss, newton_residual_max=0.0,
                                 label="run-a", log10_k=np.array([1.0, 2.0]), log10_scale=-2.5)


@pytest.mark.parametrize("policy", ["physical", "-2.5", "fitted"])
def test_the_guarded_refit_runs_under_the_parents_scale_policy(monkeypatch, policy):
    seen = []
    monkeypatch.setattr(score._fit, "fit_campaign",
                        lambda ch, runs, **kw: seen.append(kw) or ([_result()], -2.5))
    child = types.SimpleNamespace(constant_names=["k1", "k2"])
    monkeypatch.setattr(score.ScoredCandidate, "child", property(lambda self: child))
    sc = score.ScoredCandidate(rewrite=None)
    sc.warm_start = [{"k1": 1.0, "k2": 2.0}]
    sc.threshold = 1.01
    ev = types.SimpleNamespace(runs=[None], settings={"scale": policy}, log10_scale=[-2.5],
                               rss_total=1.0)
    score.refit_with_guards(sc, ev)
    assert seen[0]["scale"] == policy


def test_a_parent_without_a_recorded_scale_is_refitted_under_the_default():
    assert score.parent_scale({}) == "fitted"


def test_an_unreadable_recorded_scale_is_refused_by_name():
    with pytest.raises(score.EvidenceMismatch, match="scale"):
        score.parent_scale({"scale": "sometimes"})


def test_the_joint_refit_holds_the_scale_the_parent_held(monkeypatch):
    run = types.SimpleNamespace(physical_log10_scale=-2.0)
    assert score.joint_scale_pins({"scale": "physical"}, [run, run]) == {"log10_scale": -2.0}
    assert score.joint_scale_pins({"scale": "-1.5"}, [run]) == {"log10_scale": -1.5}
    assert score.joint_scale_pins({}, [run]) is None
    with pytest.raises(score.EvidenceMismatch, match="physical"):
        score.joint_scale_pins({"scale": "physical"}, [types.SimpleNamespace()])
