"""The editing layer: each move is the limit it says it is, and refuses what it is not."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from tcat_reduce import network

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
PARENT = SPECS / "model-spec-co-ox-reversible-full.json"
ELEY_RIDEAL = SPECS / "model-spec-co-ox-eley-rideal.json"

pytestmark = pytest.mark.skipif(not PARENT.exists(), reason="spec examples not generated")

PARENT_LOG10 = {"k1": 6.6, "k_1": 2.3, "k2": 4.0, "k_2": 0.9, "k3": 3.9, "k_3": 5.4,
                "k4": 3.6, "k_4": 2.4, "k5": 3.0, "k_5": 1.0}


def _parent():
    return json.loads(PARENT.read_text("utf-8"))


def _science(document):
    """The hashed content of a spec minus its prose: what two specs must share
    to be one mechanism (spec_id and names are prose to this comparison)."""
    return {
        "adsorbates": document["mechanism"]["adsorbates"],
        "gas": document["mechanism"]["gas"],
        "steps": [(s["equation"], s["reversible"], s.get("constraint"))
                  for s in document["mechanism"]["steps"]],
        "free_parameters": document["free_parameters"],
        "parameter_transform": document.get("parameter_transform"),
    }


def test_making_step_5_irreversible_then_merging_4_and_5_reproduces_the_eley_rideal_example():
    """The committed four-step spec was written by hand as 'steps 4 and 5
    merged; CO2* removed'. The tool re-derives it, which is the test that the
    merge move means what the hand-written derivation meant."""
    first = network.make_irreversible(_parent(), 5)
    assert first.removed == ("k_5",) and first.added == () and first.n_removed == 1
    second = network.merge_steps(first.document, 4, 5)
    assert second.removed == ("k_4", "k5") and second.n_removed == 2
    assert _science(second.document) == _science(json.loads(ELEY_RIDEAL.read_text("utf-8")))
    assert "CO2*" in second.derivation and "k5 -> inf" in second.derivation


def test_the_merged_step_keeps_the_examples_canonical_equation_form():
    second = network.merge_steps(network.make_irreversible(_parent(), 5).document, 4, 5)
    assert second.document["mechanism"]["steps"][3]["equation"] == "CO* + O* -> CO2 + 2 *"


def test_mergeable_pairs_names_only_a_quasi_steady_intermediate_of_an_irreversible_consumer():
    assert network.mergeable_pairs(_parent()) == []                 # S5 is reversible
    assert network.mergeable_pairs(network.make_irreversible(_parent(), 5).document) \
        == [(4, 5, "CO2*")]


def test_merge_refuses_an_intermediate_with_a_second_producer_or_consumer():
    doc = network.make_irreversible(_parent(), 5).document
    doc["mechanism"]["steps"].append({"equation": "CO2* + * -> CO* + O*", "reversible": False})
    doc["free_parameters"].append({"name": "k6", "bounds": [-8, 13]})
    assert network.mergeable_pairs(doc) == []
    with pytest.raises(ValueError, match="do not share an intermediate"):
        network.merge_steps(doc, 4, 5)


def test_merge_renumbers_the_constants_after_the_consumer_and_records_the_map():
    """Merging 1 and 2 through a synthetic intermediate shifts every later name."""
    doc = _parent()
    # Make S2 the ONLY consumer of CO*, irreversibly, so (1, 2, CO*) is
    # mergeable; the chemistry is nonsense, the bookkeeping is the point.
    doc["mechanism"]["steps"][1] = {"equation": "CO* + * -> O2* + *", "reversible": False,
                                    "name": "synthetic"}
    doc["mechanism"]["steps"][3] = {"equation": "O2* + O* -> CO2* + *", "reversible": False,
                                    "name": "synthetic too"}
    doc["free_parameters"] = [p for p in doc["free_parameters"] if p["name"] not in ("k_2", "k_4")]
    pairs = network.mergeable_pairs(doc)
    assert (1, 2, "CO*") in pairs
    rw = network.merge_steps(doc, 1, 2)
    assert rw.renamed == {"k1": "k1", "k3": "k2", "k_3": "k_2", "k4": "k3", "k5": "k4", "k_5": "k_4"}
    assert rw.removed == ("k_1", "k2")
    assert [p["name"] for p in rw.document["free_parameters"]] == ["k1", "k2", "k_2", "k3", "k4", "k_4"]
    warm = rw.warm_start(PARENT_LOG10)
    assert warm["k2"] == PARENT_LOG10["k3"] and warm["k_4"] == PARENT_LOG10["k_5"]


def test_the_equilibrate_warm_start_is_the_parents_log10_ratio():
    rw = network.equilibrate(_parent(), 3)
    warm = rw.warm_start(PARENT_LOG10)
    assert warm["K3"] == pytest.approx(3.9 - 5.4)
    assert set(warm) == {"k1", "k_1", "k2", "k_2", "K3", "k4", "k_4", "k5", "k_5"}
    assert warm["k4"] == 3.6
    assert rw.removed == ("k3", "k_3") and rw.added == ("K3",) and rw.n_removed == 1


def test_K_bounds_are_the_projection_of_the_parents_box_and_units_are_the_ratio():
    rw = network.equilibrate(_parent(), 1)
    entry = next(p for p in rw.document["free_parameters"] if p["name"] == "K1")
    # k1 in [-8, 8.5], k_1 in [-8, 13]: K1 = k1 - k_1 in [-8 - 13, 8.5 + 8].
    assert entry["bounds"] == [-21.0, 16.5]
    assert entry["units"] == "log10(1/mol_frac)"
    names = [p["name"] for p in rw.document["free_parameters"]]
    assert names == ["K1", "k2", "k_2", "k3", "k_3", "k4", "k_4", "k5", "k_5"]
    surface = network.equilibrate(_parent(), 3)
    assert next(p for p in surface.document["free_parameters"] if p["name"] == "K3")["units"] == "log10(1)"


def test_equilibrate_and_irreversible_refuse_an_irreversible_or_constrained_step():
    doc = _parent()
    doc["mechanism"]["steps"][3]["reversible"] = False
    with pytest.raises(ValueError, match="irreversible"):
        network.equilibrate(doc, 4)
    with pytest.raises(ValueError, match="irreversible"):
        network.make_irreversible(doc, 4)
    doc = _parent()
    doc["mechanism"]["steps"][0]["constraint"] = {"kind": "equilibrated"}
    with pytest.raises(ValueError, match="already carries"):
        network.equilibrate(doc, 1)


def test_a_rewrite_never_carries_the_parents_lineage_or_artifact_stamp():
    doc = _parent()
    doc["extensions"] = {"artifact_id": "spec-x-2026-09-28-abcdef"}
    doc["provenance"] = "spec-x-2026-09-28-abcdef"
    for rw in (network.equilibrate(doc, 1), network.make_irreversible(doc, 1)):
        assert "derived_from" not in rw.document and "derivation" not in rw.document
        assert "provenance" not in rw.document
        # extensions carries only the child's OWN lineage of constants, never the parent's stamp
        assert set(rw.document["extensions"]) == {"parameter_lineage"}


def test_the_sympy_elimination_takes_the_physical_root_of_a_quadratic_relation():
    rw = network.equilibrate(_parent(), 3)
    expr = rw.eliminated["theta_O_s"]
    assert expr.startswith("sqrt(K3)"), expr           # the +sqrt branch, not -sqrt


def test_the_sympy_rate_law_of_an_equilibrated_step_matches_the_dae_integrator_numerically():
    """The closed form sympy prints beside the constraint and the DAE the
    integrator solves are two statements of one model: on the DAE trajectory
    the eliminated coverage equals sympy's expression of the others."""
    jnp = pytest.importorskip("jax.numpy")
    import sympy as sp

    from tcat_kinetics import integrate as it
    from tcat_kinetics import mechanism as mech_mod

    for pos in (1, 3, 5):
        rw = network.equilibrate(_parent(), pos)
        child = mech_mod.from_document(rw.document)
        (target, expr), = rw.eliminated.items()
        symbols = sorted(sp.sympify(expr).free_symbols, key=str)
        f = sp.lambdify(symbols, sp.sympify(expr), "numpy")
        warm = rw.warm_start(PARENT_LOG10)
        k = 10.0 ** jnp.asarray([warm[n] for n in child.constant_names])
        n = 401
        co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
        y = jnp.asarray(np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)]))
        integrate, _ = it.compile_integrator(child)
        traj, worst = integrate(k, y, 0.05, jnp.zeros(4))
        assert float(worst) < 1e-9
        traj = np.asarray(traj)[1:]
        columns = {f"theta_{a.replace('*', '_s')}": traj[:, i] for i, a in enumerate(child.adsorbates)}
        columns.update({"y_CO": np.asarray(y)[1:, 0], "y_O2": np.asarray(y)[1:, 1],
                        "y_CO2": np.asarray(y)[1:, 2], f"K{pos}": float(10 ** warm[f"K{pos}"])})
        predicted = f(*[columns[str(s)] for s in symbols])
        got = columns[target]
        assert np.max(np.abs(predicted - got)) < 1e-9, (pos, np.max(np.abs(predicted - got)))


def test_apply_dispatches_by_move_name_and_refuses_an_unknown_one():
    assert network.apply(_parent(), "equilibrate", (2,)).move == "equilibrate"
    with pytest.raises(ValueError, match="unknown move"):
        network.apply(_parent(), "irreversible", (2,))       # not a move: it breaks closure
    with pytest.raises(ValueError, match="unknown move"):
        network.apply(_parent(), "remove", (2,))


# ---------------------------------------------------------------- lump (cross-step)

def _rung3():
    """A mid-ladder mechanism: S4 equilibrated, S2 and S5 irreversible."""
    doc = network.equilibrate(_parent(), 4).document
    doc = network.make_irreversible(doc, 2).document
    return network.make_irreversible(doc, 5).document


def test_lumpable_pairs_names_an_equilibrated_producer_and_an_irreversible_consumer():
    assert network.lumpable_pairs(_parent()) == []
    assert network.lumpable_pairs(network.equilibrate(_parent(), 4).document) == []   # S5 reversible
    assert network.lumpable_pairs(_rung3()) == [(4, 5, "CO2*")]


def test_lumping_through_the_equilibrated_intermediate_writes_the_site_divisor():
    rw = network.lump_steps(_rung3(), 4, 5)
    step = rw.document["mechanism"]["steps"][3]
    assert step["equation"] == "CO* + O* -> CO2 + 2 *" and step["reversible"] is False
    assert step["rate_law"]["site_exponent"] == -1
    assert [a["name"] for a in rw.document["mechanism"]["adsorbates"]] == ["CO*", "O2*", "O*"]
    assert rw.removed == ("K4", "k5") and rw.added == ("k4'",) and rw.n_removed == 1
    # the lumped constant is K4 k5: a MODIFIED constant, so it carries a prime
    assert [p["name"] for p in rw.document["free_parameters"]] == ["k1", "k_1", "k2", "k3", "k_3", "k4'"]
    assert step["modified"] == ["forward"]
    assert "theta_*^-1" in rw.derivation


def test_the_lumped_constants_warm_start_is_the_parents_log10_product():
    rw = network.lump_steps(_rung3(), 4, 5)
    warm = rw.warm_start({"k1": 3.43, "k_1": 0.57, "k2": -0.37, "k3": 0.16, "k_3": 12.99,
                          "K4": -1.68, "k5": 7.49})
    assert warm["k4'"] == pytest.approx(-1.68 + 7.49)
    assert warm["k_3"] == 12.99 and "K4" not in warm and "k5" not in warm


def test_the_lumped_constants_box_is_the_sum_of_the_parents_boxes():
    rw = network.lump_steps(_rung3(), 4, 5)
    entry = next(p for p in rw.document["free_parameters"] if p["name"] == "k4'")
    # K4 in [-21, 21] (the projection of k4, k_4 in [-8, 13]) and k5 in [-8, 13].
    assert entry["bounds"] == [-29.0, 34.0] and entry["units"] == "log10(1/s)"


def test_lump_refuses_a_pair_that_is_not_lumpable():
    with pytest.raises(ValueError, match="lumpable pairs here"):
        network.lump_steps(network.equilibrate(_parent(), 4).document, 4, 5)


def test_the_lumped_child_validates_against_the_data_standard():
    from tcat_data import validate_model_spec

    assert validate_model_spec(network.lump_steps(_rung3(), 4, 5).document).ok


def test_an_equilibrated_producer_is_lumpable_and_never_mergeable():
    """Found on a measured ladder: `merge(4, 5)` was proposed on a mechanism whose
    S4 is equilibrated (no forward constant to keep), and the rewrite's renumbering
    disagreed with the parser. That intermediate is `lump`'s case."""
    doc = _rung3()
    assert network.mergeable_pairs(doc) == []
    assert network.lumpable_pairs(doc) == [(4, 5, "CO2*")]
    with pytest.raises(ValueError, match="do not share an intermediate"):
        network.merge_steps(doc, 4, 5)


# ------------------------------------------------- qss (Briggs-Haldane)

def _rung_irr5():
    """S5 irreversible, S4 reversible and kinetic: CO2* is a Briggs-Haldane intermediate."""
    return network.make_irreversible(_parent(), 5).document


def test_qss_candidates_names_a_single_producer_single_consumer_intermediate():
    from tcat_reduce import qss

    # S5 reversible is fine since 2026-09-28 (the consumer's reverse becomes the
    # lumped step's reverse); CO* is not a candidate because S4's forward side
    # carries O* beside it, which the 1 + Q m grammar cannot write.
    assert qss.qss_candidates(_parent()) == [("CO2*", 4, 5)]
    assert qss.qss_candidates(_rung_irr5()) == [("CO2*", 4, 5)]
    assert qss.qss_candidates(_rung3()) == []                        # S4 equilibrated: lump's case


def test_the_quasi_steady_lump_writes_the_briggs_haldane_denominator_and_sympy_certifies_it():
    from tcat_reduce import qss

    rw = qss.qss_lump(_rung_irr5(), "CO2*")
    step = rw.document["mechanism"]["steps"][3]
    assert step["equation"] == "CO* + O* -> CO2 + 2 *" and step["reversible"] is False
    block = step["rate_law"]["denominator"]
    assert block["constant_term"] == 1.0
    assert block["terms"] == [{"constant": "Q4a", "factors": {"*": 1},
                               "ratio_of": {"numerator": "k_4", "denominator": "k5"}}]
    assert "site_exponent" not in step["rate_law"]
    assert rw.removed == ("k_4", "k5") and rw.added == ("Q4a",) and rw.n_removed == 1
    assert [p["name"] for p in rw.document["free_parameters"]] == ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "Q4a"]
    assert "could not certify" not in rw.derivation
    assert "theta_CO2_s" in rw.eliminated


def test_the_quasi_steady_constants_warm_start_is_the_parents_log10_ratio_and_its_box_the_difference():
    from tcat_reduce import qss

    rw = qss.qss_lump(_rung_irr5(), "CO2*")
    warm = rw.warm_start({"k1": 3.4, "k_1": 0.6, "k2": -0.3, "k_2": -3.0, "k3": 0.2, "k_3": 5.0,
                          "k4": 4.0, "k_4": 4.5, "k5": 3.0})
    assert warm["Q4a"] == pytest.approx(1.5) and warm["k4"] == 4.0 and "k5" not in warm
    q = next(p for p in rw.document["free_parameters"] if p["name"] == "Q4a")
    assert q["bounds"] == [-21.0, 21.0] and q["units"] == "log10(1)"


def test_the_quasi_steady_child_validates_and_integrates_on_the_plain_path():
    jnp = pytest.importorskip("jax.numpy")
    from tcat_data import validate_model_spec
    from tcat_kinetics import integrate as it
    from tcat_kinetics import mechanism as mech_mod
    from tcat_reduce import qss

    rw = qss.qss_lump(_rung_irr5(), "CO2*")
    assert validate_model_spec(rw.document).ok
    child = mech_mod.from_document(rw.document)
    warm = rw.warm_start({"k1": 3.4, "k_1": 0.6, "k2": -0.3, "k_2": -3.0, "k3": 0.2, "k_3": 5.0,
                          "k4": 4.0, "k_4": 4.5, "k5": 3.0})
    integrate, _ = it.compile_integrator(child)
    n = 401
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    y = jnp.asarray(np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)]))
    traj, worst = integrate(10.0 ** jnp.asarray([warm[k] for k in child.constant_names]), y, 0.05, jnp.zeros(3))
    assert float(worst) < 1e-9 and float(traj.min()) > -1e-8


def test_qss_refuses_an_intermediate_that_is_not_a_single_pair():
    from tcat_reduce import qss

    with pytest.raises(ValueError, match="candidates here"):
        qss.qss_lump(_parent(), "O*")           # two producers (S3 makes two), one consumer


def test_every_rewrite_records_its_constants_lineage_for_the_fitters_seed():
    from tcat_reduce import qss

    assert network.equilibrate(_parent(), 4).document["extensions"]["parameter_lineage"]["K4"] == \
        {"kind": "ratio", "of": ["k4", "k_4"]}
    assert network.lump_steps(_rung3(), 4, 5).document["extensions"]["parameter_lineage"]["k4'"] == \
        {"kind": "product", "of": ["K4", "k5"]}
    assert qss.qss_lump(_rung_irr5(), "CO2*").document["extensions"]["parameter_lineage"]["Q4a"] == \
        {"kind": "ratio", "of": ["k_4", "k5"]}
    merged = network.merge_steps(network.make_irreversible(_parent(), 5).document, 4, 5)
    assert merged.document["extensions"]["parameter_lineage"]["k4"] == {"kind": "same", "of": ["k4"]}


# ------------------------------------------- reversible, closure and joint (2026-09-28)

CLOSURE = SPECS / "model-spec-co-ox-reversible.json"
THERMO = SPECS / "model-spec-co-ox-thermo.json"


def _closure():
    if not CLOSURE.exists():
        pytest.skip("closure example not generated")
    return json.loads(CLOSURE.read_text("utf-8"))


def _thermo():
    if not THERMO.exists():
        pytest.skip("thermo example not generated")
    return json.loads(THERMO.read_text("utf-8"))


def test_the_quasi_steady_lump_of_a_reversible_consumer_keeps_a_lumped_reverse_and_sympy_certifies_it():
    """CO2* quasi-steady with S5 reversible: the merged step is reversible, its
    reverse k_-4 k_-5 / k_5 (detailed balance on the Briggs-Haldane numerator),
    so no irreversibility is assumed and closure survives. Net one parameter."""
    from tcat_reduce import qss

    rw = qss.qss_lump(_parent(), "CO2*")
    step = rw.document["mechanism"]["steps"][3]
    assert step["equation"] == "CO* + O* -> CO2 + 2 *" and step["reversible"] is True
    assert "constraint" not in step
    assert [p["name"] for p in rw.document["free_parameters"]] == \
        ["k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "k_4'", "Q4a"]
    assert rw.removed == ("k_4", "k5", "k_5") and rw.added == ("Q4a", "k_4'") and rw.n_removed == 1
    assert step["modified"] == ["reverse"]
    lineage = rw.document["extensions"]["parameter_lineage"]
    assert lineage["k_4'"] == {"kind": "product", "of": ["k_4", "k_5"], "over": ["k5"]}
    assert lineage["Q4a"] == {"kind": "ratio", "of": ["k_4", "k5"]}
    assert "could not certify" not in rw.derivation
    warm = rw.warm_start({"k1": 3.4, "k_1": 0.6, "k2": -0.3, "k_2": -3.0, "k3": 0.2, "k_3": 5.0,
                          "k4": 4.0, "k_4": 4.5, "k5": 3.0, "k_5": 1.0})
    assert warm["Q4a"] == pytest.approx(1.5) and warm["k_4'"] == pytest.approx(4.5 + 1.0 - 3.0)


def test_the_reversible_briggs_haldane_child_integrates_and_is_the_fast_intermediate_limit_of_its_parent():
    jnp = pytest.importorskip("jax.numpy")
    from tcat_kinetics import integrate as it
    from tcat_kinetics import mechanism as mech_mod
    from tcat_reduce import qss

    rw = qss.qss_lump(_parent(), "CO2*")
    parent = mech_mod.from_document(_parent())
    child = mech_mod.from_document(rw.document)
    base = {"k1": 3.4, "k_1": 0.6, "k2": -0.3, "k_2": -3.0, "k3": 0.2, "k_3": 5.0,
            "k4": 2.0, "k_4": 3.0, "k5": 3.0, "k_5": 1.0}
    n = 401
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    y = jnp.asarray(np.column_stack([co, np.full(n, 0.19), np.full(n, 0.02)]))   # CO2 present: the reverse acts
    integ_c, _ = it.compile_integrator(child)
    warm = rw.warm_start(base)
    traj_c, worst_c = integ_c(10.0 ** jnp.asarray([warm[k] for k in child.constant_names]), y, 0.05, jnp.zeros(3))
    assert float(worst_c) < 1e-9
    integ_p, _ = it.compile_integrator(parent)
    gaps = []
    for m in (2.0, 4.0, 6.0):
        # k5 -> inf at fixed Q = k_4/k5 (k_4 scales with it) and fixed K_rev = k_4 k_5/k5 (k_5 stays)
        at = dict(base); at["k5"] = base["k5"] + m; at["k_4"] = base["k_4"] + m
        traj_p, worst_p = integ_p(10.0 ** jnp.asarray([at[k] for k in parent.constant_names]), y, 0.05, jnp.zeros(4))
        assert float(worst_p) < 1e-6
        gaps.append(float(jnp.max(jnp.abs(traj_p[:, :3] - traj_c))))
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 1e-4, gaps


def test_the_quasi_steady_lump_on_a_closure_specification_inherits_the_closure():
    from tcat_kinetics import mechanism as mech_mod
    from tcat_kinetics import thermo
    from tcat_reduce import qss

    rw = qss.qss_lump(_closure(), "CO2*")
    step = rw.document["mechanism"]["steps"][3]
    assert step["reversible"] is True and step["constraint"]["kind"] == "thermodynamic_closure"
    child = mech_mod.from_document(rw.document)
    assert child.constant_names == ("k1", "k_1", "k2", "k_2", "k3", "k_3", "k4", "Q4a")
    assert child.derived_names == ("k_4~closure",)
    assert rw.removed == ("k5", "k_5") and rw.added == ("Q4a",) and rw.n_removed == 1
    cm = thermo.closure_map(child, 460.0)
    assert cm.derived_names == ("k_4~closure",)


def test_equilibrating_a_closure_step_removes_only_its_forward_and_derives_its_K():
    from tcat_kinetics import mechanism as mech_mod
    from tcat_reduce import network

    rw = network.equilibrate(_closure(), 4)
    constraint = rw.document["mechanism"]["steps"][3]["constraint"]
    assert constraint["kind"] == "thermodynamic_closure" and constraint["equilibrated"] is True
    assert rw.removed == ("k4",) and rw.added == () and rw.n_removed == 1
    child = mech_mod.from_document(rw.document)
    assert "k4" not in child.constant_names and child.derived_names == ("K4~closure",)
    assert [p["name"] for p in rw.document["free_parameters"]] == list(child.constant_names)


def test_a_joint_specification_rewrites_its_physical_parameters_under_every_move():
    from tcat_kinetics import mechanism as mech_mod
    from tcat_kinetics.thermo_model import build_from_spec
    from tcat_reduce import network, qss

    parent = build_from_spec(mech_mod.from_document(_thermo()), [])
    qe = network.equilibrate(_thermo(), 2)
    names = [p["name"] for p in qe.document["free_parameters"]]
    assert "log10A_k2" not in names and "Ea_k2" not in names and not any(n.startswith("K") for n in names)
    child = build_from_spec(mech_mod.from_document(qe.document), [])
    assert child.n_params == parent.n_params - 2 and set(child.names) == set(names) | {"log10_scale"}

    bh = qss.qss_lump(_thermo(), "CO2*")
    names = [p["name"] for p in bh.document["free_parameters"]]
    assert not any(n.endswith("_k5") or n.endswith("CO2*") for n in names)
    assert names[-2:] == ["dH_Q4a", "dS_Q4a"]
    child = build_from_spec(mech_mod.from_document(bh.document), [])
    assert child.n_params == parent.n_params - 2 and child.q_names == ("Q4a",)
    assert set(child.names) == set(names) | {"log10_scale"}


def test_a_joint_flat_direction_is_read_into_the_step_and_adsorbate_vocabulary():
    from tcat_reduce import propose

    found, extra = propose.proposals_for_loadings(_thermo(), {"log10A_k3": 0.8, "Ea_k3": -0.6}, {})
    assert [c.key for c in found] == [("equilibrate", (3,))]
    found, extra = propose.proposals_for_loadings(_thermo(), {"dH_CO2*": 0.7, "dS_CO2*": 0.7}, {})
    assert [c.key for c in found] == [("qss", (4, 5))] and found[0].proposed_from["species"] == "CO2*"


def test_equilibrating_a_briggs_haldane_step_removes_its_dead_denominator_constant():
    """A merged step's one denominator divides both directions, so `K Pf = Pr`
    holds whatever Q is: equilibrating it is a valid limit (PI, 2026-09-29) and
    the rate law then describes nothing. Until this test the block stayed and
    the parser packed Q as a free constant no row read -- a dead parameter
    counted against the F-gate (found on a joint ladder)."""
    from tcat_kinetics import mechanism as mech_mod
    from tcat_reduce import qss

    doc = qss.qss_lump(_rung_irr5(), "CO2*").document
    doc["mechanism"]["steps"][3]["reversible"] = True          # the reversible Briggs-Haldane form
    doc["free_parameters"].append({"name": "k_4", "bounds": [-8, 13]})
    rw = network.equilibrate(doc, 4)
    step = rw.document["mechanism"]["steps"][3]
    assert step["constraint"]["kind"] == "equilibrated" and "rate_law" not in step
    names = [p["name"] for p in rw.document["free_parameters"]]
    assert "Q4a" not in names and "K4" in names and "k4" not in names and "k_4" not in names
    assert set(rw.removed) == {"k4", "k_4", "Q4a"} and rw.added == ("K4",)
    child = mech_mod.from_document(rw.document)
    assert child.constant_names == tuple(names)
    assert child.n_constants == len(names) and "Q4a" not in child.constant_names
    assert "Q4a" in rw.derivation


def test_the_joint_verdict_gates_on_the_certificate_before_the_ratio():
    """The rule, readable: no certificate or an inadmissible one refuses whatever
    the ratio; an admissible one is judged by the F-form ratio alone. Until
    2026-09-29 the inline rule read `not converged and ratio > 1`, which let an
    unconverged child through whenever its ratio was below one."""
    from tcat_reduce.score import joint_verdict

    assert joint_verdict(float("nan"), 1e-12, 0.5, 1.01)[0] == "refit-inadmissible"
    assert joint_verdict(1.0, None, 0.5, 1.01)[0] == "refit-inadmissible"
    assert joint_verdict(1.0, 1e-3, 0.5, 1.01)[0] == "refit-inadmissible"
    assert joint_verdict(1.0, float("inf"), 0.5, 1.01)[0] == "refit-inadmissible"
    assert joint_verdict(1.0, 1e-12, 0.5, 1.01) == ("accepted", "")
    assert joint_verdict(1.0, 1e-12, 1.005, 1.01) == ("accepted", "")
    assert joint_verdict(1.0, 1e-12, 1.5, 1.01) == ("rejected", "")


# ------------------------------------------------ vanish: species limits


def _merged_irreversible():
    doc = network.make_irreversible(network.make_irreversible(_parent(), 4).document, 5).document
    return network.apply(doc, "merge", (4, 5)).document


def test_vanish_on_the_vacancy_is_the_saturated_surface_with_k1_as_the_unit():
    rw = network.apply(_merged_irreversible(), "vanish", ("*",))
    assert rw.removed == ("k1",) and rw.n_removed == 1
    assert rw.linear == {"k2'": {"k2": 1.0, "k1": -1.0}, "k3'": {"k3": 1.0, "k1": -1.0}}
    q = rw.document["mechanism"]["quasi_steady"]
    assert q[0]["species"] == "*" and q[0]["reference"] == {"step": 1, "direction": "forward"}
    # the closed form a reader expects: the vacancy's balance, linear in w
    (expr,) = rw.eliminated.values()
    assert "k_1*theta_CO_s" in expr and "y_CO" in expr
    lineage = rw.document["extensions"]["parameter_lineage"]
    assert lineage["k2'"] == {"kind": "product", "of": ["k2"], "over": ["k1"]}
    # every scaled constant is primed, on its step, and nothing else is
    marks = {s["name"]: s.get("modified") for s in rw.document["mechanism"]["steps"]}
    assert marks["S2 O2 adsorption"] == ["forward"] and marks["S1 CO adsorption"] is None


def test_vanish_on_o_star_scales_the_quadratic_term_by_the_square_of_its_unit():
    rw = network.apply(_merged_irreversible(), "vanish", ("O*",))
    assert rw.removed == ("k4",)
    assert rw.linear == {"k_3'": {"k_3": 1.0, "k4": -2.0}}
    assert network.vanish_direction(_merged_irreversible(), "O*") == {"k_3": 2.0, "k4": 1.0}


def test_two_vanishes_compose_and_the_warm_start_is_the_embedding_point_of_both():
    parent = _merged_irreversible()
    a = network.apply(parent, "vanish", ("*",))
    b = network.apply(a.document, "vanish", ("O*",))
    from tcat_kinetics import mechanism as mech_mod
    from tcat_data import validate_model_spec

    assert mech_mod.from_document(b.document).constant_names == ("k_1", "k2'", "k_2", "k3'", "k_3'")
    assert validate_model_spec(b.document).ok
    par = {"k1": 6.71, "k_1": 0.98, "k2": 5.39, "k_2": 1.07, "k3": 3.89, "k_3": 10.02, "k4": 5.44}
    warm = b.warm_start(a.warm_start(par))
    assert warm == pytest.approx({"k_1": 0.98, "k2'": 5.39 - 6.71, "k_2": 1.07,
                                  "k3'": 3.89 - 6.71, "k_3'": 10.02 - 2 * 5.44})


def test_a_step_move_on_a_document_with_a_vanished_species_is_refused():
    """The step moves renumber steps; the quasi-steady references are step numbers."""
    a = network.apply(_merged_irreversible(), "vanish", ("*",))
    with pytest.raises(ValueError, match="Take step limits before species limits"):
        network.apply(a.document, "equilibrate", (2,))


def test_a_species_already_vanished_or_never_produced_is_not_a_candidate():
    a = network.apply(_merged_irreversible(), "vanish", ("*",))
    names = [x for x, _ in network.vanishable_species(a.document)]
    assert "*" not in names and "O*" in names
    with pytest.raises(ValueError, match="cannot be taken to zero"):
        network.apply(a.document, "vanish", ("*",))


def test_a_joint_document_offers_every_species_limit_and_refuses_one_without_the_parents_values():
    thermo = SPECS / "model-spec-co-ox-thermo.json"
    if not thermo.exists():
        pytest.skip("thermo example not generated")
    doc = json.loads(thermo.read_text("utf-8"))
    names = [x for x, _ in network.vanishable_species(doc)]
    assert set(names) == {"*", "CO*", "O2*", "O*", "CO2*"}
    with pytest.raises(ValueError, match="parent_values"):
        network.apply(doc, "vanish", ("*",))       # the reference adsorbate comes from the fit


def test_lineage_composes_across_rungs_to_the_input_specification():
    """merge(4,5) -> vanish(O*) -> vanish(*): the minted child must say what each
    constant is in terms of the INPUT's constants, which is what tcat-fit seeds from."""
    parent = network.make_irreversible(network.make_irreversible(_parent(), 4).document, 5).document
    a = network.apply(parent, "merge", (4, 5))
    b = network.apply(a.document, "vanish", ("O*",))
    c = network.apply(b.document, "vanish", ("*",))
    lineage = network.compose_lineage([a.document, b.document, c.document])
    assert lineage["k_3'"] == {"kind": "product", "of": ["k_3"], "over": ["k4", "k4"]}
    assert lineage["k2'"] == {"kind": "product", "of": ["k2"], "over": ["k1"]}
    assert lineage["k_1"] == {"kind": "same", "of": ["k_1"]}
    # and it agrees with chaining the rewrites' own warm starts
    par = {"k1": 6.71, "k_1": 0.98, "k2": 5.39, "k_2": 1.07, "k3": 3.89, "k_3": 10.02,
           "k4": 5.44, "k5": 12.96}
    chained = c.warm_start(b.warm_start(a.warm_start(par)))
    for name, rule in lineage.items():
        value = sum(par[n] for n in rule["of"]) - sum(par[n] for n in rule.get("over", []))
        assert value == pytest.approx(chained[name])


CLOSURE = SPECS / "model-spec-co-ox-reversible.json"


@pytest.mark.skipif(not CLOSURE.exists(), reason="spec examples not generated")
def test_qss_after_equilibrating_step_2_takes_the_physical_root_not_a_crash():
    """tcat-reduce#8: after equilibrate(2), the CO2* balance is quadratic and at one
    sample point both roots are complex; the branch must still be found (the minus
    root, the one that vanishes with k4), and the structured law certified."""
    child = network.apply(json.loads(CLOSURE.read_text("utf-8")), "equilibrate", (2,)).document
    rw = network.apply(child, "qss", (4, 5))
    assert rw.document["spec_id"].endswith("-qe2-qss45")
    assert "- sqrt(" in rw.eliminated["theta_CO2_s"]
    assert "could not certify" not in rw.derivation


def test_physical_branch_skips_points_where_no_root_is_a_coverage_and_refuses_ties():
    import sympy as sp

    t = sp.Symbol("theta_X", positive=True)
    k = sp.Symbol("k1", positive=True)
    # roots k/10 and 10k: on k in [0.01, 100] the first is a coverage wherever any
    # root is (k <= 10), the second only for k <= 0.1 -- and is refused elsewhere
    near, far = {t: k / 10}, {t: 10 * k}
    assert network._physical_branch([far, near], {"X": t}, {}, {1: k}) is near
    assert network._physical_branch([near, dict(near)], {"X": t}, {}, {1: k}) is None


LH3 = {
    "schema_version": "0.9.0", "spec_id": "lh3", "family": "microkinetic", "name": "LH3",
    "parameter_transform": "log10",
    "mechanism": {
        "sites": [{"name": "*", "density": 1.0}],
        "gas": [{"name": "CO"}, {"name": "O2"}, {"name": "CO2"}],
        "adsorbates": [{"name": "CO*", "site": "*", "composition": {"C": 1, "O": 1}},
                       {"name": "O*", "site": "*", "composition": {"O": 1}}],
        "steps": [{"equation": "CO + * -> CO*", "name": "R1", "reversible": True},
                  {"equation": "O2 + 2 * -> 2 O*", "name": "R2", "reversible": True},
                  {"equation": "CO* + O* -> CO2 + 2 *", "name": "R3", "reversible": True}],
        "activity_basis": "mole_fraction", "gas_constant_J_per_mol_K": 8.314},
    "free_parameters": [{"name": n, "bounds": [-16.0, 14.0]}
                        for n in ("k1", "k_1", "k2", "k_2", "k3", "k_3")],
}


def test_equilibrating_the_last_step_of_a_closed_cycle_is_refused_at_the_rewrite():
    """Steps 1 and 3 equilibrated leave step 2 the only kinetic step of the cycle;
    equilibrating it too makes the three relations dependent (rank 2 of 3) and the
    child unintegrable. Refused as a REWRITE, by `apply`, naming the reason -- so the
    ladder records `rewrite-refused` instead of a refit failure after scoring."""
    two = network.apply(network.apply(copy.deepcopy(LH3), "equilibrate", (1,)).document,
                        "equilibrate", (3,)).document
    with pytest.raises(ValueError, match=r"dependent \(rank 2 of 3\)"):
        network.apply(two, "equilibrate", (2,))
    # any two of the three are independent and allowed
    network.apply(network.apply(copy.deepcopy(LH3), "equilibrate", (2,)).document,
                  "equilibrate", (3,))
