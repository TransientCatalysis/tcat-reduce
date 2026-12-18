"""Every refusal at the tool boundary, each by its named reason.

A reduction against the wrong fit, a fit that is not a solution, a joint fit or
an axial spec would each produce a plausible child with no error anywhere; the
declaration asks for refusals, not warnings. Exercised on a `RunContext` over a
real local store with hand-planted artifacts, so no fit has to run.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tcat_tool.sdk.contract import RunContext, ToolError
from tcat_tool.sdk.store.local import LocalStore

from tcat_reduce import cli

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
PARENT = SPECS / "model-spec-co-ox-reversible-full.json"

pytestmark = pytest.mark.skipif(not PARENT.exists(), reason="spec examples not generated")

SPEC_ID = "spec-co-ox-5step-reversible-full-2026-09-28-aaaaaa"
FIT_ID = "fit-campaign-2026-09-28-bbbbbb"


def _plant(store: LocalStore, artifact_id: str, files: dict) -> None:
    """A hand-planted artifact; the store insists on a provenance record."""
    files = {"provenance.json": {"artifact_id": artifact_id, "inputs": []}} | files
    with store.staging() as workdir:
        for name, payload in files.items():
            (workdir / name).write_text(json.dumps(payload), encoding="utf-8")
        store.put(workdir, artifact_id, durability="ephemeral")


def _good_run(label="run-186c"):
    return {"label": label, "temperature_K": 459.15, "constants": ["k1"], "log10_k": [1.0],
            "log10_scale": -4.0, "residual_sum_of_squares": 1.0, "newton_residual_max": 1e-15,
            "jacobian_source": "ad-verified", "geometry": {"flat_directions": [{"k1": 1.0}]},
            "r_squared": 0.94, "optimality": 1e-8, "converged": True}


@pytest.fixture
def store(tmp_path):
    local = LocalStore(tmp_path / "store")
    _plant(local, SPEC_ID, {"model-spec.json": json.loads(PARENT.read_text("utf-8"))})
    return local


def _ctx(store, tmp_path, inputs, **params):
    return RunContext(artifact_id="red-test-2026-09-28-cccccc", workdir=tmp_path / "work",
                      inputs=list(inputs), parameters=dict(params), durability="ephemeral",
                      store=store, args=None)


def test_method_is_required_and_mbam_is_declared_but_not_implemented_here(store, tmp_path):
    with pytest.raises(ToolError, match="`method` is required"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID]))
    with pytest.raises(ToolError, match="not implemented here"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="mbam"))
    with pytest.raises(ToolError, match="registry names"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="drg"))


def test_step_tolerance_is_refused_under_limit_ladder(store, tmp_path):
    with pytest.raises(ToolError, match="step_tolerance is a geodesic tolerance"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder",
                         step_tolerance=0.001))


def test_an_ensemble_whose_provenance_does_not_name_the_spec_at_input_0_is_refused(store, tmp_path):
    _plant(store, FIT_ID, {"provenance.json": {"artifact_id": FIT_ID, "inputs": ["spec-other-2026-09-28-dddddd"]},
                           "report.json": {"runs": [_good_run()]}})
    with pytest.raises(ToolError, match="is not a fit of input 0"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder"))


def test_a_parent_with_an_inadmissible_certificate_is_refused(store, tmp_path):
    bad = _good_run() | {"newton_residual_max": 9.0}
    _plant(store, FIT_ID, {"provenance.json": {"artifact_id": FIT_ID, "inputs": [SPEC_ID]}, "report.json": {"runs": [bad]}})
    with pytest.raises(ToolError, match="not a solution of the equations"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder"))


def test_a_parent_below_the_r2_floor_is_refused_by_name(store, tmp_path):
    """A measured run once cold-started to a negative R2 and the ladder accepted
    rungs relative to that non-fit."""
    bad = _good_run(label="run-210c") | {"r_squared": -0.2, "optimality": 1e-9}
    _plant(store, FIT_ID, {"provenance.json": {"artifact_id": FIT_ID, "inputs": [SPEC_ID]}, "report.json": {"runs": [bad]}})
    with pytest.raises(ToolError, match=r"run-210c is not an optimum to reduce: R2 -0.2 is below 0.8"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder"))


def test_a_parent_that_did_not_converge_is_refused_by_name(store, tmp_path):
    bad = _good_run() | {"r_squared": 0.94, "optimality": 3e-4}
    _plant(store, FIT_ID, {"provenance.json": {"artifact_id": FIT_ID, "inputs": [SPEC_ID]}, "report.json": {"runs": [bad]}})
    with pytest.raises(ToolError, match=r"did not converge: first-order optimality 0.0003 is above 1e-06"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder"))


def test_a_joint_parent_is_gated_on_its_mean_r2_and_optimality(store, tmp_path):
    joint = {"parameters": ["dH_CO*"], "theta": [1.0], "geometry": {}, "jacobian_source": "verified",
             "per_run_r_squared": [0.92, 0.90, -0.5], "optimality": 1e-8}
    _plant(store, FIT_ID, {"provenance.json": {"artifact_id": FIT_ID, "inputs": [SPEC_ID]}, "report.json": joint})
    with pytest.raises(ToolError, match=r"the joint fit is not an optimum to reduce: R2 0.44"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder"))


def test_a_report_that_predates_the_quality_fields_is_not_refused(store, tmp_path):
    """Older stores carry neither r_squared nor optimality per run; the gate
    notes their absence and the OTHER refusals still decide."""
    old = {k: v for k, v in _good_run().items() if k not in ("r_squared", "optimality")}
    _plant(store, FIT_ID, {"provenance.json": {"artifact_id": FIT_ID, "inputs": [SPEC_ID]}, "report.json": {"runs": [old]}})
    # the gate passes and the run goes on to rebuild the evidence, which this
    # planted fixture (no data inputs) cannot supply: whatever it raises, it is
    # not the quality gate
    with pytest.raises(Exception) as info:
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder"))
    assert "not an optimum" not in str(info.value) and "did not converge" not in str(info.value)


def test_a_parent_whose_jacobian_is_unverifiable_is_refused(store, tmp_path):
    bad = _good_run() | {"jacobian_source": "none"}
    _plant(store, FIT_ID, {"provenance.json": {"artifact_id": FIT_ID, "inputs": [SPEC_ID]}, "report.json": {"runs": [bad]}})
    with pytest.raises(ToolError, match="unverifiable"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder"))


def test_a_joint_fit_against_a_per_temperature_spec_is_refused_as_a_parameterisation_mismatch(store, tmp_path):
    _plant(store, FIT_ID, {"provenance.json": {"artifact_id": FIT_ID, "inputs": [SPEC_ID]},
                           "report.json": {"parameters": ["dH_CO*"], "theta": [1.0], "geometry": {},
                                           "jacobian_source": "verified"}})
    with pytest.raises(ToolError, match="has no thermodynamics block but the evidence is a joint"):
        cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder"))


def test_an_axial_spec_is_refused_with_its_named_follow_up(tmp_path):
    axial = SPECS / "model-spec-co-ox-axial.json"
    if not axial.exists():
        pytest.skip("axial example not generated")
    local = LocalStore(tmp_path / "store")
    axial_id = "spec-co-ox-5step-axial-2026-09-28-eeeeee"
    _plant(local, axial_id, {"model-spec.json": json.loads(axial.read_text("utf-8"))})
    with pytest.raises(ToolError, match="axially-dispersed bed"):
        cli._reduce(_ctx(local, tmp_path, [axial_id, FIT_ID], method="limit-ladder"))


def test_the_recomputed_parent_rss_must_agree_with_the_reported_one():
    """`parent_evidence` is the guard; a report whose RSS this toolchain cannot
    reproduce is refused by name rather than reduced against."""
    from tcat_reduce import score

    class Run:
        label = "run-186c"

    with pytest.raises(score.EvidenceMismatch, match="does not match rebuilt run"):
        score.parent_evidence(None, [Run()], {"runs": [_good_run(label="other")]}, {})


def test_hashed_parameters_are_present_only_when_given_so_a_dry_run_needs_no_method():
    parser = cli.REDUCE.build_parser()
    args = parser.parse_args(["--in", SPEC_ID, "--in", FIT_ID, "--dry-run"])
    assert cli._reduce_hashed(args, {}) == {}
    args = parser.parse_args(["--in", SPEC_ID, "--in", FIT_ID, "--method", "limit-ladder",
                              "--target-parameters", "6"])
    assert cli._reduce_hashed(args, {}) == {"method": "limit-ladder", "target_parameters": 6}
    assert cli._reduce_hashed(args, {"target_parameters": "5"})["target_parameters"] == 5
    # Absent, max_candidates is not hashed: every id minted before it existed is unchanged.
    assert "max_candidates" not in cli._reduce_hashed(args, {})
    args = parser.parse_args(["--in", SPEC_ID, "--in", FIT_ID, "--method", "limit-ladder",
                              "--max-candidates", "9"])
    assert cli._reduce_hashed(args, {}) == {"method": "limit-ladder", "max_candidates": 9}
    assert cli._reduce_hashed(args, {"max_candidates": "8"})["max_candidates"] == 8


def test_max_candidates_below_one_or_fractional_is_refused(store, tmp_path):
    for bad in (0, -2, 2.5):
        with pytest.raises(ToolError, match="max_candidates must be a whole number"):
            cli._reduce(_ctx(store, tmp_path, [SPEC_ID, FIT_ID], method="limit-ladder",
                             max_candidates=bad))


def test_every_candidate_row_is_read_from_the_result_objects():
    """No literal move name, verdict or derivation is stamped into a row
    (a report field is READ, never stamped): the writer reads them off the Rewrite and the
    ScoredCandidate. A source scan holds the writer to that."""
    import ast
    import inspect

    from tcat_reduce import score

    tree = ast.parse(inspect.getsource(score.as_row))
    literals = {node.value for node in ast.walk(tree)
                if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    for forbidden in ("accepted", "rejected", "equilibrate", "irreversible", "merge",
                      "limit-ladder"):
        assert forbidden not in literals, f"as_row stamps {forbidden!r} as a literal"


def test_a_child_fits_row_carries_which_constants_rest_on_the_held_scale():
    """A child refitted per temperature holds the anchor's scale on every other run;
    a constant determined only through it is not identifiable there, and the row
    says which and why rather than leaving a bare False."""
    from types import SimpleNamespace

    from tcat_reduce import network, score

    rewrite = network.apply(json.loads(PARENT.read_text("utf-8")), "equilibrate", (1,))
    result = SimpleNamespace(label="run-a", constant_names=("K1", "k2"), log10_k=[1.0, 2.0],
                             r_squared=0.99, newton_residual_max=1e-12,
                             jacobian_source="ad-verified", identifiable=[True, False],
                             conditional_on={"k2": ["log10_scale"]}, multistart_total=2,
                             multistart_refused=0, geometry={})
    scored = score.ScoredCandidate(rewrite=rewrite, results=[result], log10_scale=-3.0,
                                   rss_child=[1.0], ratio=1.0, threshold=1.01,
                                   verdict="accepted")
    evidence = SimpleNamespace(rss_reported=[1.0], rss_recomputed=[1.0], rss_total=1.0,
                               n_eff=[100.0], n_parameters=10)
    row = score.as_row(scored, evidence, proposed_from={}, direction_scan_result=None)
    assert row["child_fit"]["runs"][0]["conditional_on"] == {"k2": ["log10_scale"]}
