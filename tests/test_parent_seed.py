"""`parent-seed.json`: a non-optimal parent's refit starts where the ladder found it out.

Contract 0.8.0 (tcat-campaign-coox#28; PI, 2026-10-12). The document has the shape
tcat-fit reads as an anchor, so the refit's provenance cites this rung.
"""

from __future__ import annotations

from types import SimpleNamespace

from tcat_reduce.cli import parent_seed_document


def _rung(verdict, point, spec="co-ox-parent"):
    return {"parent_spec_id": spec,
            "chosen": {"move": "vanish", "steps": ["O*"], "verdict": verdict, "ratio": 0.89,
                       "threshold": 1.0127,
                       "reachability": {"reachable": True, "parent_point": point}}}


JOINT = {"parameters": ["dH_CO*", "dS_CO*", "log10_scale"], "values": [-54.5, -37.7, -1.5]}
PER_T = [{"run": "run5", "parameters": ["k1", "k_1", "log10_scale"], "values": [6.7, 1.0, -2.24]},
         {"run": "run3", "parameters": ["k1", "k_1", "log10_scale"], "values": [6.9, 1.1, -2.20]}]
RUNS = [SimpleNamespace(label="run5", temperature_K=459.15), SimpleNamespace(label="run3", temperature_K=464.15)]


def test_a_joint_parent_not_optimal_rung_writes_parameters_and_theta():
    doc = parent_seed_document([_rung("parent-not-optimal", JOINT)], RUNS, "spec-co-ox-2026-10-12-aaaaaa")
    assert doc["parameters"] == JOINT["parameters"] and doc["theta"] == JOINT["values"]
    assert doc["seed_of"] == "co-ox-parent" and doc["seed_of_artifact"] == "spec-co-ox-2026-10-12-aaaaaa"
    assert doc["from_rung"] == 1 and "runs" not in doc


def test_a_per_temperature_point_becomes_anchor_runs_with_temperatures():
    doc = parent_seed_document([_rung("parent-not-optimal", PER_T)], RUNS, "spec-x-2026-10-12-aaaaaa")
    first = doc["runs"][0]
    assert first == {"label": "run5", "temperature_K": 459.15, "constants": ["k1", "k_1"],
                     "log10_k": [6.7, 1.0], "log10_scale": -2.24}
    assert doc["runs"][1]["temperature_K"] == 464.15


def test_no_seed_for_any_other_verdict_and_a_later_rung_names_no_input_artifact():
    for verdict in ("accepted", "unreachable", "undetermined", "rejected"):
        assert parent_seed_document([_rung(verdict, JOINT)], RUNS, "spec-x-2026-10-12-aaaaaa") is None
    assert parent_seed_document([], RUNS, "spec-x-2026-10-12-aaaaaa") is None
    two = [_rung("accepted", None, spec="first"), _rung("parent-not-optimal", JOINT, spec="second")]
    doc = parent_seed_document(two, RUNS, "spec-x-2026-10-12-aaaaaa")
    assert doc["seed_of"] == "second" and doc["from_rung"] == 2 and "seed_of_artifact" not in doc
