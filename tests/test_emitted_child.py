"""Which child a ladder emits: the last one the gate ACCEPTED.

A ladder walks on only from an accepted rung, so the rung it stops on can hold a
candidate the gate did not accept. Until 2026-11-11 that candidate was the
artifact: `model-spec.json` was the rejected child, `reduce-report.json` named it
as `child_spec_id` with its count of free constants, and `stop_reason` said, in
the same document, that it had been rejected. Whoever refitted the artifact was
fitting a model the gate had refused.

The first half tests the rule on rewrites of a real specification. The second
runs the tool's own loop, with the scoring scripted so that no fit has to run,
and reads the files the artifact would carry.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tcat_tool.sdk.contract import RunContext
from tcat_tool.sdk.store.local import LocalStore

from tcat_reduce import cli, network, propose, score

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
PARENT = SPECS / "model-spec-co-ox-reversible-full.json"

pytestmark = pytest.mark.skipif(not PARENT.exists(), reason="spec examples not generated")

SPEC_ID = "spec-co-ox-5step-reversible-full-2026-11-11-aaaaaa"
FIT_ID = "fit-campaign-2026-11-11-bbbbbb"
RED_ID = "red-co-ox-5step-reversible-full-2026-11-11-cccccc"

NOT_ACCEPTED = ("rejected", "unreachable", "undetermined", "parent-not-optimal", "refit-inadmissible")


def _parent() -> dict:
    return json.loads(PARENT.read_text("utf-8"))


def _rung(parent_document: dict, move: str, steps: tuple, verdict: str) -> dict:
    """One rung as `cli._reduce` records it, around a real rewrite."""
    rewrite = network.apply(parent_document, move, steps)
    return {"parent_spec_id": parent_document["spec_id"],
            "candidates": [{"move": rewrite.move, "steps": list(rewrite.steps),
                            "derivation": rewrite.derivation, "verdict": verdict}],
            "chosen": {"move": rewrite.move, "steps": list(rewrite.steps), "verdict": verdict,
                       "ratio": 1.0, "threshold": 1.01, "reachability": None},
            "child_document": rewrite.document}


def _equilibrated_steps(document: dict) -> list[int]:
    return [i + 1 for i, step in enumerate(document["mechanism"]["steps"])
            if (step.get("constraint") or {}).get("kind") == "equilibrated"]


def _names(document: dict) -> list[str]:
    return [p["name"] for p in document["free_parameters"]]


# ------------------------------------------------------------------ the rule

@pytest.mark.parametrize("verdict", NOT_ACCEPTED)
def test_a_rung_that_was_not_accepted_never_displaces_the_last_accepted_child(verdict):
    first = _rung(_parent(), "equilibrate", (1,), "accepted")
    second = _rung(first["child_document"], "equilibrate", (5,), verdict)
    rungs = [first, second]
    index = cli.emitted_rung(rungs)
    assert index == 0
    emitted = cli.emitted_child_document(rungs, index, SPEC_ID, RED_ID)
    # the CONTENT is the accepted child's: step 1 equilibrated, step 5 still kinetic
    assert emitted["spec_id"] == first["child_document"]["spec_id"]
    assert _equilibrated_steps(emitted) == [1]
    assert "K1" in _names(emitted) and "K5" not in _names(emitted)
    assert {"k5", "k_5"} <= set(_names(emitted))
    assert emitted["mechanism"] == first["child_document"]["mechanism"]
    # and it is described by the rungs walked to reach it, not by the one after
    assert emitted["derivation"] == first["candidates"][0]["derivation"]
    assert "; then" not in emitted["derivation"]
    lineage = emitted["extensions"]["parameter_lineage"]
    assert lineage == network.compose_lineage([first["child_document"]])
    assert "K5" not in lineage
    assert emitted["derived_from"] == f"art://{SPEC_ID}" and emitted["provenance"] == RED_ID
    # the rejected candidate is still whole in its rung
    assert _equilibrated_steps(second["child_document"]) == [1, 5]


def test_a_ladder_whose_every_rung_was_accepted_emits_the_last_child_composed_to_the_input():
    first = _rung(_parent(), "equilibrate", (1,), "accepted")
    second = _rung(first["child_document"], "equilibrate", (5,), "accepted")
    rungs = [first, second]
    index = cli.emitted_rung(rungs)
    assert index == 1
    emitted = cli.emitted_child_document(rungs, index, SPEC_ID, RED_ID)
    assert _equilibrated_steps(emitted) == [1, 5]
    assert emitted["derivation"] == (first["candidates"][0]["derivation"] + "; then "
                                     + second["candidates"][0]["derivation"])
    assert emitted["extensions"]["parameter_lineage"] == network.compose_lineage(
        [first["child_document"], second["child_document"]])


@pytest.mark.parametrize("verdict", NOT_ACCEPTED)
def test_when_the_first_rung_is_not_accepted_its_candidate_is_emitted_with_its_verdict(verdict):
    """No accepted child exists; the declaration asks for the candidate to be
    minted rather than suppressed, and the report says what it is."""
    rungs = [_rung(_parent(), "equilibrate", (1,), verdict)]
    index = cli.emitted_rung(rungs)
    assert index == 0 and rungs[index]["chosen"]["verdict"] == verdict
    assert _equilibrated_steps(cli.emitted_child_document(rungs, index, SPEC_ID, RED_ID)) == [1]


def test_emitting_a_child_leaves_the_rungs_record_of_it_untouched():
    first = _rung(_parent(), "equilibrate", (1,), "accepted")
    before = json.dumps(first, sort_keys=True)
    cli.emitted_child_document([first], 0, SPEC_ID, RED_ID)
    assert json.dumps(first, sort_keys=True) == before


# ------------------------------------------------------------- the tool's loop

def _plant(store: LocalStore, artifact_id: str, files: dict, inputs=()) -> None:
    files = {"provenance.json": {"artifact_id": artifact_id, "inputs": list(inputs)}} | files
    with store.staging() as workdir:
        for name, payload in files.items():
            (workdir / name).write_text(json.dumps(payload), encoding="utf-8")
        store.put(workdir, artifact_id, durability="ephemeral")


def _run_scripted_ladder(tmp_path, monkeypatch, verdicts, target, guarded_rss=None,
                         max_candidates=None, seen=None):
    """`cli._reduce` end to end with the scoring scripted: rung n proposes one
    equilibration and the gate returns `verdicts[n]`. Everything else is the
    tool's own code: the loop, the rewrites, the emitted files. With
    `guarded_rss` the winner's guarded refit is the tool's own too, over a
    fitter that returns that residual sum of squares."""
    store = LocalStore(tmp_path / "store")
    _plant(store, SPEC_ID, {"model-spec.json": _parent()})
    run = {"label": "run-a", "temperature_K": 450.0, "constants": ["k1"], "log10_k": [1.0],
           "log10_scale": -4.0, "residual_sum_of_squares": 1.0, "newton_residual_max": 1e-15,
           "jacobian_source": "ad-verified", "geometry": {}, "r_squared": 0.95,
           "optimality": 1e-9, "converged": True}
    _plant(store, FIT_ID, {"report.json": {"runs": [run]}}, inputs=[SPEC_ID])

    moves = [("equilibrate", (1,)), ("equilibrate", (5,)), ("equilibrate", (2,))]
    evidence = SimpleNamespace(n_eff=[100.0], parameter_names=["k1"], settings={},
                               runs=[None], log10_scale=[-4.0], rss_total=1.0)
    calls = {"rung": 0}

    def candidates(document, _evidence, _report, *, max_candidates):
        if seen is not None:
            seen.append(max_candidates)
        move, steps = moves[calls["rung"]]
        proposed = {"direction": {}, "sensitivity": 1e-7}
        ranking = [{"move": move, "steps": list(steps), "sensitivity": 1e-7, "proposed": True}]
        return [propose.Candidate(move, steps, proposed)], ranking, []

    def scored(rewrites, _evidence, log=None):
        verdict = verdicts[calls["rung"]]
        calls["rung"] += 1
        out = []
        for rw in rewrites:
            ratio = {"accepted": 1.0, "refit-failed": float("nan")}.get(verdict, 1.2)
            sc = score.ScoredCandidate(rewrite=rw, ratio=ratio, threshold=1.01, verdict=verdict,
                                       message="RuntimeError: scripted" if verdict == "refit-failed"
                                       else "")
            sc.warm_start = [{n: 0.0 for n in sc.child.constant_names}]
            out.append(sc)
        return out

    def guarded(best, _evidence):
        best.results = [SimpleNamespace(as_dict=lambda: {})]
        return best

    def row(sc, _evidence, *, proposed_from, direction_scan_result):
        return {"move": sc.rewrite.move, "steps": list(sc.rewrite.steps),
                "derivation": sc.rewrite.derivation, "verdict": sc.verdict, "ratio": sc.ratio,
                "message": sc.message, "child_spec_id": sc.rewrite.document["spec_id"]}

    monkeypatch.setattr(score, "rebuild_runs", lambda *a, **k: (
        [SimpleNamespace(label="run-a", temperature_K=450.0)], {}))
    monkeypatch.setattr(score, "parent_evidence", lambda *a, **k: evidence)
    monkeypatch.setattr(propose, "candidates_from_evidence", candidates)
    monkeypatch.setattr(score, "score_candidates_parallel", scored)
    monkeypatch.setattr(score, "reachability", lambda *a, **k: {"reachable": True, "message": "reachable"})
    if guarded_rss is None:
        monkeypatch.setattr(score, "refit_with_guards", guarded)
    else:
        fitted = SimpleNamespace(residual_sum_of_squares=guarded_rss, newton_residual_max=1e-15,
                                 label="run-a", as_dict=lambda: {})
        monkeypatch.setattr(score._fit, "fit_campaign", lambda *a, **k: ([fitted], -4.0))
    monkeypatch.setattr(score, "direction_scan", lambda *a, **k: {})
    monkeypatch.setattr(score, "as_row", row)
    monkeypatch.setattr(score, "evidence_from_results", lambda *a, **k: evidence)

    workdir = tmp_path / "work"
    workdir.mkdir()
    parameters = {"method": "limit-ladder"}
    if target is not None:
        parameters["target_parameters"] = target
    if max_candidates is not None:
        parameters["max_candidates"] = max_candidates
    cli._reduce(RunContext(artifact_id=RED_ID, workdir=workdir, inputs=[SPEC_ID, FIT_ID],
                           parameters=parameters, durability="ephemeral", store=store, args=None))
    return (json.loads((workdir / "model-spec.json").read_text("utf-8")),
            json.loads((workdir / "reduce-report.json").read_text("utf-8")))


def test_the_tool_emits_the_accepted_child_when_the_next_rung_is_rejected(tmp_path, monkeypatch):
    spec, report = _run_scripted_ladder(tmp_path, monkeypatch, ["accepted", "rejected"], target=3)
    assert len(report["rungs"]) == 2
    # the emitted specification IS rung 1's child, by content
    assert _equilibrated_steps(spec) == [1]
    assert "K1" in _names(spec) and "K5" not in _names(spec) and "k5" in _names(spec)
    assert spec["spec_id"] == report["rungs"][0]["child_document"]["spec_id"]
    assert spec["mechanism"] == report["rungs"][0]["child_document"]["mechanism"]
    assert "; then" not in spec["derivation"]
    # and the report's top level describes that specification
    assert report["child_spec_id"] == spec["spec_id"]
    assert report["child_n_free_constants"] == len(_names(spec)) == 9
    assert report["child_verdict"] == "accepted" and report["child_rung"] == 1
    assert report["accepted_rungs"] == 1
    assert report["derivation"] == spec["derivation"]
    assert report["stop_reason"] == "the best candidate of rung 2 was rejected"
    # the rejected candidate is fully recorded where it was tried
    rejected = report["rungs"][1]
    assert rejected["chosen"]["verdict"] == "rejected" and rejected["chosen"]["steps"] == [5]
    assert _equilibrated_steps(rejected["child_document"]) == [1, 5]
    assert rejected["candidates"][0]["child_spec_id"] == rejected["child_document"]["spec_id"]
    assert rejected["child_document"]["spec_id"] != report["child_spec_id"]


def test_a_rung_whose_every_candidate_failed_is_recorded_with_the_move_and_the_reason(
        tmp_path, monkeypatch):
    """Rung 2's only candidate fails its refit. Until 2026-11-12 the ladder stopped
    without recording the rung, so the move and the reason were on stderr only."""
    spec, report = _run_scripted_ladder(tmp_path, monkeypatch, ["accepted", "refit-failed"],
                                        target=3)
    assert len(report["rungs"]) == 2
    failed = report["rungs"][1]
    assert failed["chosen"]["verdict"] == cli.NO_SCORABLE_CANDIDATE
    assert "child_document" not in failed
    assert [(c["move"], c["steps"], c["verdict"]) for c in failed["candidates"]] == \
        [("equilibrate", [5], "refit-failed")]
    assert "scripted" in failed["candidates"][0]["message"]
    assert "equilibrate(5,): refit-failed: RuntimeError: scripted" in report["stop_reason"]
    # the emitted child is still rung 1's, the last accepted one
    assert report["child_rung"] == 1 and report["accepted_rungs"] == 1
    assert spec["spec_id"] == report["rungs"][0]["child_document"]["spec_id"]


def test_the_tool_emits_the_last_child_when_every_rung_is_accepted(tmp_path, monkeypatch):
    spec, report = _run_scripted_ladder(tmp_path, monkeypatch, ["accepted", "accepted"], target=8)
    assert _equilibrated_steps(spec) == [1, 5]
    assert report["child_spec_id"] == spec["spec_id"] == report["rungs"][1]["child_document"]["spec_id"]
    assert report["child_n_free_constants"] == len(_names(spec)) == 8
    assert report["child_verdict"] == "accepted" and report["child_rung"] == 2
    assert report["accepted_rungs"] == 2 and "; then" in spec["derivation"]


@pytest.mark.parametrize("target", [None, 3])
def test_the_tool_mints_a_rejected_first_rung_with_its_verdict_at_the_top_of_the_report(
        tmp_path, monkeypatch, target):
    """Nothing was accepted, so there is no accepted child to emit; the candidate
    is minted as the declaration asks, and nothing in the report calls it accepted."""
    spec, report = _run_scripted_ladder(tmp_path, monkeypatch, ["rejected"], target=target)
    assert len(report["rungs"]) == 1 and _equilibrated_steps(spec) == [1]
    assert report["child_spec_id"] == spec["spec_id"]
    assert report["child_verdict"] == "rejected" and report["accepted_rungs"] == 0
    assert report["child_rung"] == 1


def test_a_winner_whose_guarded_refit_misses_the_threshold_is_reported_rejected_not_accepted(
        tmp_path, monkeypatch):
    """The scoring fit passed the gate; the guarded refit, whose numbers the
    report quotes, did not. The rung is rejected, and nothing is emitted as
    accepted."""
    spec, report = _run_scripted_ladder(tmp_path, monkeypatch, ["accepted"], target=3,
                                        guarded_rss=1.2)
    chosen = report["rungs"][0]["chosen"]
    assert chosen["ratio"] == pytest.approx(1.2) and chosen["verdict"] == "rejected"
    assert report["child_verdict"] == "rejected" and report["accepted_rungs"] == 0
    assert report["stop_reason"] == "the best candidate of rung 1 was rejected"


def test_max_candidates_reaches_the_proposer_on_every_rung_and_is_reported(tmp_path, monkeypatch):
    """A hashed parameter must be READ: the value passed is the cap every rung's
    proposer receives, and the report carries the value used, not the constant."""
    seen = []
    _, report = _run_scripted_ladder(tmp_path, monkeypatch, ["accepted", "rejected"], target=3,
                                     max_candidates=7, seen=seen)
    assert seen == [7, 7] and report["max_candidates"] == 7


def test_absent_max_candidates_is_the_methods_four(tmp_path, monkeypatch):
    seen = []
    _, report = _run_scripted_ladder(tmp_path, monkeypatch, ["rejected"], target=None, seen=seen)
    assert seen == [propose.MAX_CANDIDATES] == [4] and report["max_candidates"] == 4
