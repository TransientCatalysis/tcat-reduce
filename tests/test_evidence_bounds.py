"""Bounds passed to the evidence fit narrow the parent, and survive onto every child.

tcat-fit's joint paths read a hashed `bounds` (contract 0.11.0): a physical prior
supplied per fit that may only narrow the specification's box. The evidence fit's
optimum and every reachability verdict are statements about that narrowed box, so
the ladder reduces the narrowed parent and each child carries the image of it (PI,
2026-12-16). Before this, `vanish` on a joint specification wrote each child's box
as the image of the DEFAULT box: a bound declared on the parent -- in the spec or
at fit time -- was dropped on the first species limit.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tcat_kinetics import mechanism as mech_mod
from tcat_kinetics.thermo_model import build_from_spec
from tcat_tool.sdk.contract import ToolError

from tcat_reduce import cli, network

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
TST = SPECS / "model-spec-co-ox-tst.json"
pytestmark = pytest.mark.skipif(not TST.exists(), reason="spec examples not generated")

PASSED = {"dH_O*": [-250.0, -120.0], "dHact_k4": [40.0, 120.0], "dH_CO*": [-200.0, -80.0]}


def _doc():
    return json.loads(TST.read_text("utf-8"))


def _box(document):
    model = build_from_spec(mech_mod.from_document(document), ())
    return {n: (float(lo), float(hi)) for n, lo, hi in zip(model.names, model.lower, model.upper)}


def _midpoint(document):
    return {n: 0.5 * (lo + hi) for n, (lo, hi) in _box(document).items()}


def _evidence(passed):
    record = {"parameters": {"bounds": json.dumps(passed)}}
    report = {"bounds_passed": {n: {"specification": [-1e9, 1e9], "passed": list(b)}
                                for n, b in passed.items()}}
    return record, report


def test_a_vanish_child_keeps_the_bounds_its_joint_parent_declares():
    """The defect: a surviving original parameter reverted to the default box."""
    parent = _doc()
    for entry in parent["free_parameters"]:
        if entry["name"] in PASSED:
            entry["bounds"] = PASSED[entry["name"]]
    child = network.apply(parent, "vanish", ("CO2*",), parent_values=_midpoint(parent)).document
    box = _box(child)
    for name, bounds in PASSED.items():
        assert box[name] == tuple(bounds), name


def test_a_second_rung_reads_the_original_box_from_the_first_childs_extensions():
    """H_TS4 mixes dHact_k4, dH_CO* and dH_O* once O* vanishes, so its box is the
    image of the NARROWED box: [40 - 200 - 250, 120 - 80 - 120]."""
    parent = _doc()
    for entry in parent["free_parameters"]:
        if entry["name"] in PASSED:
            entry["bounds"] = PASSED[entry["name"]]
    values = _midpoint(parent)
    first = network.apply(parent, "vanish", ("CO2*",), parent_values=values).document
    assert first["extensions"][network.INNER_BOUNDS_KEY]["dH_O*"] == PASSED["dH_O*"]
    second = network.apply(first, "vanish", ("O*",), parent_values=values).document
    box = _box(second)
    assert box["H_TS4"] == (-410.0, -80.0)
    assert box["dH_CO*"] == tuple(PASSED["dH_CO*"])


def test_an_unbounded_parent_reduces_exactly_as_before():
    """No bound declared beyond the defaults: the child box is the default image."""
    parent = _doc()
    child = network.apply(parent, "vanish", ("CO2*",), parent_values=_midpoint(parent)).document
    from tcat_kinetics.thermo_model import landscape_names

    names, before = landscape_names(child)                 # what vanish wrote until now
    assert {e["name"]: tuple(e["bounds"]) for e in child["free_parameters"]} == {
        n: before[n] for n in names if n != "log10_scale"}
    assert network.INNER_BOUNDS_KEY not in (child.get("extensions") or {}) or \
        child["extensions"][network.INNER_BOUNDS_KEY] == network.inner_bounds(parent)


def test_the_evidence_fits_passed_bounds_narrow_the_parent_and_are_reported():
    record, report = _evidence(PASSED)
    narrowed, applied = cli._evidence_bounds(_doc(), record, report, joint=True)
    box = _box(narrowed)
    for name, bounds in PASSED.items():
        assert box[name] == tuple(bounds)
        assert applied[name]["passed"] == bounds
    assert applied["dH_O*"]["specification"] == list(_box(_doc())["dH_O*"])


def test_no_passed_bounds_leaves_the_parent_untouched():
    doc = _doc()
    out, applied = cli._evidence_bounds(doc, {"parameters": {}}, {}, joint=True)
    assert out is doc and applied == {}


@pytest.mark.parametrize("case", ["report-only", "disagree", "unknown-name", "widens", "per-temperature"])
def test_evidence_bounds_that_cannot_be_trusted_are_refused_by_name(case):
    record, report = _evidence(PASSED)
    joint = True
    if case == "report-only":
        record = {"parameters": {}}
    elif case == "disagree":
        report = copy.deepcopy(report)
        report["bounds_passed"]["dH_O*"]["passed"] = [-260.0, -120.0]
    elif case == "unknown-name":
        record, report = _evidence({"dH_X*": [-10.0, 0.0]})
    elif case == "widens":
        record, report = _evidence({"dH_O*": [-400.0, -120.0]})
    else:
        joint = False
    with pytest.raises(ToolError):
        cli._evidence_bounds(_doc(), record, report, joint=joint)


def test_the_cli_narrows_the_parent_before_it_builds_the_evidence():
    """Order is what makes it reach the ladder: the narrowing must sit between
    loading the evidence and recomputing the parent from it."""
    source = Path(cli.__file__).read_text("utf-8")
    body = source[source.index("def _reduce("):]
    load = body.index("_load_evidence(ctx, parent_document)")
    narrow = body.index("_evidence_bounds(parent_document, record, report, joint)")
    evidence = body.index("score.joint_evidence if joint else score.parent_evidence")
    assert load < narrow < evidence


class _Reached(Exception):
    pass


def test_the_tool_hands_the_narrowed_parent_to_the_evidence_it_reduces_against(tmp_path, monkeypatch):
    """`cli._reduce` end to end up to the evidence: the parent the ladder's
    evidence, reachability and refits are built from is the narrowed one."""
    from tcat_tool.sdk.contract import RunContext
    from tcat_tool.sdk.store.local import LocalStore

    from tcat_reduce import score

    spec_id, fit_id = "spec-co-ox-tst-2026-12-16-aaaaaa", "fit-campaign-2026-12-16-bbbbbb"
    store = LocalStore(tmp_path / "store")

    def plant(artifact_id, files, provenance):
        with store.staging() as workdir:
            (workdir / "provenance.json").write_text(json.dumps(
                {"artifact_id": artifact_id} | provenance), encoding="utf-8")
            for name, payload in files.items():
                (workdir / name).write_text(json.dumps(payload), encoding="utf-8")
            store.put(workdir, artifact_id, durability="ephemeral")

    record, report = _evidence(PASSED)
    plant(spec_id, {"model-spec.json": _doc()}, {"inputs": []})
    joint = {"parameters": ["dH_O*"], "theta": [-150.0], "geometry": {},
             "jacobian_source": "verified", "per_run_r_squared": [0.95], "optimality": 1e-9,
             "newton_residual_max": 1e-15} | report
    plant(fit_id, {"report.json": joint}, {"inputs": [spec_id]} | record)

    seen = {}

    def evidence(mech, runs, report, settings):
        seen["box"] = _box(mech.document)
        raise _Reached

    monkeypatch.setattr(score, "rebuild_runs", lambda *a, **k: ([], dict(record["parameters"])))
    monkeypatch.setattr(score, "joint_evidence", evidence)
    (tmp_path / "work").mkdir()
    ctx = RunContext(artifact_id="red-test-2026-12-16-cccccc", workdir=tmp_path / "work",
                     inputs=[spec_id, fit_id], parameters={"method": "limit-ladder"},
                     durability="ephemeral", store=store, args=None)
    with pytest.raises(_Reached):
        cli._reduce(ctx)
    for name, bounds in PASSED.items():
        assert seen["box"][name] == tuple(bounds), name
