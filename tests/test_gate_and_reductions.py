"""The per-temperature gate judges the fit the report quotes, and every sum of
squares is exactly rounded.

The guarded refit of a rung's winner is the fit whose constants, intervals and
geometry the report carries and the next rung reads. Until 2026-11-12 it updated
the ratio and kept the SCORING fit's verdict, and the tool then stamped the
winner `accepted`; a guarded refit that missed the threshold, or whose trajectory
was not a solution, was reported accepted on the strength of another fit.

A sum of squares two processes may each compute must not be a BLAS reduction: a
dot product's last bit depends on the buffer's alignment, and an array unpickled
from a worker sits differently from one allocated in the parent
(`tcat_fit.parallel.sum_of_squares`). The scoring here runs in worker processes.
"""

from __future__ import annotations

import ast
import inspect
import types

import numpy as np
import pytest

from tcat_reduce import score


def _result(rss, certificate=0.0, label="run-a"):
    return types.SimpleNamespace(residual_sum_of_squares=rss, newton_residual_max=certificate,
                                 label=label, log10_k=np.array([1.0, 2.0]), log10_scale=-2.5)


def _guarded_refit(monkeypatch, *, rss, certificate=0.0, scored_verdict="accepted"):
    """`refit_with_guards` with the fitter replaced: the scoring fit had passed."""
    child = types.SimpleNamespace(constant_names=["k1", "k2"])
    monkeypatch.setattr(score._fit, "fit_campaign",
                        lambda ch, runs, **kw: ([_result(rss, certificate)], -2.5))
    monkeypatch.setattr(score.ScoredCandidate, "child", property(lambda self: child))
    sc = score.ScoredCandidate(rewrite=None)
    sc.warm_start = [{"k1": 1.0, "k2": 2.0}]
    sc.threshold, sc.ratio, sc.verdict = 1.01, 1.0, scored_verdict
    ev = types.SimpleNamespace(runs=[None], settings={}, log10_scale=[-2.5], rss_total=1.0)
    return score.refit_with_guards(sc, ev)


# ------------------------------------------------------------------ the gate

def test_a_guarded_refit_that_misses_the_threshold_is_rejected_though_its_scoring_fit_passed(monkeypatch):
    sc = _guarded_refit(monkeypatch, rss=1.2)
    assert sc.ratio == pytest.approx(1.2)
    assert sc.verdict == "rejected"


def test_a_guarded_refit_whose_trajectory_is_not_a_solution_is_inadmissible_whatever_its_ratio(monkeypatch):
    sc = _guarded_refit(monkeypatch, rss=0.9, certificate=1e-3)
    assert sc.verdict == "refit-inadmissible" and "run-a" in sc.message


@pytest.mark.parametrize("scored_verdict", ["accepted", "parent-not-optimal"])
def test_a_guarded_refit_inside_the_threshold_is_accepted_on_its_own_numbers(monkeypatch, scored_verdict):
    sc = _guarded_refit(monkeypatch, rss=1.005, scored_verdict=scored_verdict)
    assert sc.verdict == "accepted"


def test_the_scoring_fit_and_the_guarded_refit_are_judged_by_one_function(monkeypatch):
    """Not two copies of the rule: both paths call `per_temperature_verdict`, so
    replacing it changes both verdicts."""
    monkeypatch.setattr(score, "per_temperature_verdict", lambda results, ratio, threshold: ("sentinel", "m"))
    assert _guarded_refit(monkeypatch, rss=1.005).verdict == "sentinel"
    for fn in (score.score_candidate, score.refit_with_guards):
        names = {n.func.id for n in ast.walk(ast.parse(inspect.getsource(fn)))
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        assert "per_temperature_verdict" in names, fn.__name__


def test_the_gate_reads_the_certificate_before_the_ratio_and_fails_a_ratio_that_is_not_a_number():
    gate = score.per_temperature_verdict
    assert gate([_result(0.5, certificate=float("nan"))], 0.5, 1.01)[0] == "refit-inadmissible"
    assert gate([_result(float("nan"))], 0.5, 1.01)[0] == "refit-inadmissible"
    assert gate([_result(1.0)], float("nan"), 1.01)[0] == "rejected"
    assert gate([_result(1.0)], 1.01, 1.01)[0] == "accepted"


# ------------------------------------------------------- the sums of squares

def test_no_sum_of_squares_in_score_is_a_matrix_product():
    """`r @ r` is the form that is a BLAS reduction; score.py must route every
    sum of squares through `tcat_fit.parallel.sum_of_squares` instead."""
    tree = ast.parse(inspect.getsource(score))
    offenders = [ast.unparse(n) for n in ast.walk(tree)
                 if isinstance(n, ast.BinOp) and isinstance(n.op, ast.MatMult)
                 and ast.unparse(n.left) == ast.unparse(n.right)]
    assert not offenders, offenders


def test_a_rungs_evidence_takes_its_residual_sums_of_squares_from_the_exactly_rounded_reduction(monkeypatch):
    """The evidence a rung hands the next is built from `sum_of_squares`: a
    marker value it returns is the value recorded."""
    residual = np.array([3.0, 4.0])
    monkeypatch.setattr(score, "_plain_residual", lambda mech, run, settings: (lambda v: residual))
    monkeypatch.setattr(score._threshold, "effective_n", lambda rs: 2.0)
    monkeypatch.setattr(score, "sum_of_squares", lambda v: 42.0)
    mech = types.SimpleNamespace(constant_names=["k1"])
    result = types.SimpleNamespace(log10_k=np.array([1.0]), log10_scale=-2.0)
    ev = score.evidence_from_results(mech, [types.SimpleNamespace(label="run-a")], [result], {})
    assert ev.rss_recomputed == [42.0] and ev.rss_total == 42.0
