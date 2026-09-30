"""Species limits on the JOINT (thermodynamically consistent) parameterisation.

`vanish(X)` there is G_X -> +inf with every transition state and every other
species fixed: along X's enthalpy direction the parent's constants move and the
child's do not, the parent's output converges onto the child's, and the child
holds X's unmeasurable pair (its gauge) at the parent's values. The readout then
says which elementary quantities the reduced fit still measures.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from tcat_kinetics import data as _data              # noqa: E402
from tcat_kinetics import integrate as it            # noqa: E402
from tcat_kinetics import mechanism as mech_mod      # noqa: E402
from tcat_kinetics.thermo_model import build_from_spec  # noqa: E402

from tcat_reduce import network, readout             # noqa: E402

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
THERMO = SPECS / "model-spec-co-ox-thermo.json"
pytestmark = pytest.mark.skipif(not THERMO.exists(), reason="spec examples not generated")

#: A CO-saturated surface with CO2* weakly held: the regime of the B29 joint fit.
VALUES = {"log10A_k1": 7.0, "Ea_k1": 5.0, "log10A_k2": 6.0, "Ea_k2": 10.0,
          "log10A_k3": 9.0, "Ea_k3": 60.0, "log10A_k4": 9.0, "Ea_k4": 70.0,
          "log10A_k5": 11.0, "Ea_k5": 60.0, "dH_CO*": -130.0, "dS_CO*": -150.0,
          "dH_O2*": -40.0, "dS_O2*": -120.0, "dH_O*": -60.0, "dS_O*": -60.0,
          "dH_CO2*": -20.0, "dS_CO2*": -100.0, "log10_scale": -3.5}
TEMPERATURES = (459.15, 473.15, 493.15)


def _runs(n=201):
    co = 0.01 + 0.004 * np.sign(np.sin(np.arange(n) * 0.05))
    y = np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])
    return [_data.Run(label=f"T{T:.0f}", temperature_K=T, dt=0.05, y=y, observed=np.zeros(n))
            for T in TEMPERATURES]


def _doc():
    return json.loads(THERMO.read_text("utf-8"))


def _model(doc, runs):
    return build_from_spec(mech_mod.from_document(doc), runs)


_BASE = {}


def _theta(model):
    """Any model's parameters at the ONE synthetic parent point: by name for the
    unreduced model, and for a landscape child the parent point carried into
    structure coordinates and decomposed (its embedding point)."""
    if model.inner is None and "log10A_k1" in model.names:
        return np.array([VALUES[n] for n in model.names])
    parent = _model(_doc(), model.runs)
    return model.from_structure(parent.to_structure(np.array([VALUES[n] for n in parent.names])))


def _production(model, theta):
    # Backward Euler, named. The limit is a property of the model, and SDIRK2 (the
    # default since 2026-09-29) shows it too once past the startup: on these runs the
    # only production is a 3e-7 startup spike, and the first SDIRK2 step after its
    # backward-Euler first step differs between the O* child and its pushed parent by
    # 9e-11 absolute (3e-4 of the spike); from row 3 on the gaps are 0.117, 1.8e-3,
    # 7.3e-6, 5.6e-8 at t = 0, 20, 40, 60 (measured 2026-09-29).
    integrate, production = it.compile_integrator(model.mech, it.BACKWARD_EULER_SOLVER)
    clean = it.clean_surface(model.mech)
    out = []
    for r, run in enumerate(model.runs):
        k = 10.0 ** model.log10_constants(jnp.asarray(theta), run.temperature_K, model.gas_terms[r])
        _traj, worst = integrate(k, jnp.asarray(run.y), run.dt, clean)
        assert float(worst) <= it.NEWTON_ADMISSIBLE
        out.append(np.asarray(production(k, jnp.asarray(run.y), run.dt, clean, "CO2"))[1:])
    return out


def _chain(runs, species=("CO2*", "*", "O*")):
    doc = _doc()
    steps = []
    for x in species:
        before = _model(doc, runs)
        rw = network.apply(doc, "vanish", (x,), parent_values=dict(zip(before.names, _theta(before))))
        steps.append((x, doc, before, rw))
        doc = rw.document
    return steps


def test_a_joint_vanish_removes_a_pair_and_holds_nothing():
    runs = _runs(41)
    (x, _doc0, before, rw), = _chain(runs, ("CO2*",))
    child = _model(rw.document, runs)
    assert child.held == {} and "gauge" not in rw.document["mechanism"]["quasi_steady"][0]
    assert before.n_free - child.n_free == 2 and rw.n_removed == 2
    assert rw.removed == ("dH_CO2*", "dS_CO2*")
    assert "dH_CO2*" not in child.names and "H_TS5" in child.names
    # the least-crowded reference: CO2* -> CO2 + *, not CO2* + * -> CO* + O*
    assert rw.document["mechanism"]["quasi_steady"][0]["reference"] == {"step": 5, "direction": "forward"}


def test_the_saturated_surface_reads_every_surface_energy_against_the_most_abundant_adsorbate():
    runs = _runs(41)
    steps = _chain(runs, ("CO2*", "*"))
    entry = steps[1][3].document["mechanism"]["quasi_steady"][1]
    assert entry["reference_adsorbate"] == "CO*"               # the most strongly bound
    child = _model(steps[1][3].document, runs)
    assert "dH_O2*-CO*" in child.names and "dH_CO*" not in child.names


def test_a_later_limit_raises_the_species_with_the_transition_states_around_it_held():
    """Depletion outrunning generation, in the child's own coordinates: O*'s energy
    goes up and the barrier out of it (S4, whose activation coordinates survive the
    earlier limits because no reactant of S4 vanished and S4 consumes no free site)
    comes down by as much, so the transition state does not move."""
    runs = _runs(41)
    steps = _chain(runs, ("CO2*", "*", "O*"))
    _x, doc, _before, _rw = steps[2]
    dh, _ds = network.joint_limit_directions(doc, "O*")
    assert dh == pytest.approx({"dH_O*-CO*": 1.0, "Ea_k4": -1.0})


def test_bounds_on_original_parameters_survive_onto_the_reduced_ones():
    """PI, 2026-09-30. A step no limit moves keeps its own activation parameters as
    coordinates, so their bounds are the parent's exactly; before, its transition-
    state pair carried only an interval hull, and the CO2* child reached dS#_k3 =
    +21.7 J/(mol K) on a transition-state fit."""
    runs = _runs(41)
    (_x, _doc, before, rw), = _chain(runs, ("CO2*",))
    child = _model(rw.document, runs)
    for name in ("log10A_k3", "Ea_k4", "dH_O*", "dS_CO*"):
        i, j = child.names.index(name), before.names.index(name)
        assert (child.lower[i], child.upper[i]) == (before.lower[j], before.upper[j]), name
    assert "H_TS5" in child.names            # step 5's reactant vanished: its transition state


def test_the_child_at_its_embedding_point_is_the_parent_pushed_any_distance_along_the_limit():
    runs = _runs(41)
    for x, doc, before, rw in _chain(runs):
        child = _model(rw.document, runs)
        dh, _ds = network.joint_limit_directions(doc, x)
        base = _theta(before)
        step = np.zeros(len(before.names))
        for n, v in dh.items():
            step[before.names.index(n)] = v
        T = runs[0].temperature_K
        k_child = np.asarray(child.log10_constants(jnp.asarray(_theta(child)), T, child.gas_terms[0]))
        for t in (0.0, 50.0):
            k_pushed = np.asarray(child.qss_transform @ child.inner.log10_constants(
                jnp.asarray(before.to_structure(base + t * step)), T, child.gas_terms[0]))
            assert np.allclose(k_child, k_pushed, atol=1e-9), (x, t)


@pytest.mark.parametrize("which", [0, 1, 2], ids=["CO2*", "vacancy", "O*"])
def test_the_joint_parent_converges_onto_the_joint_child_along_the_enthalpy_direction(which):
    """Gaps shrink by e^(20 kJ/mol / RT) per step at every temperature: first
    order in lambda, the signature of a limit of the discrete step."""
    runs = _runs()
    x, doc, before, rw = _chain(runs)[which]
    child = _model(rw.document, runs)
    target = _production(child, _theta(child))
    dh, _ds = network.joint_limit_directions(doc, x)
    base = _theta(before)
    step = np.zeros(len(before.names))
    for n, v in dh.items():
        step[before.names.index(n)] = v
    gaps = []
    for t in (0.0, 20.0, 40.0):
        got = _production(before, base + t * step)
        gaps.append(max(np.max(np.abs(g - c)) / np.max(np.abs(c)) for g, c in zip(got, target)))
    assert gaps[1] < gaps[0] / 20 and gaps[2] < gaps[1] / 20, gaps


def test_the_readout_reports_only_what_the_reduced_model_defines_and_equals_the_parent_there():
    runs = _runs(41)
    steps = _chain(runs)
    child = _model(steps[-1][3].document, runs)
    rows = {r["quantity"]: r for r in readout.readout(child, _theta(child), np.eye(child.n_params))}
    parent = _model(_doc(), runs)
    prow = {r["quantity"]: r["value"] for r in readout.readout(parent, _theta(parent), np.eye(parent.n_params))}
    # the CO desorption barrier survives every limit; on the saturated surface it IS H_TS1
    desorption = rows["reverse barrier (S1 CO adsorption)"]
    assert desorption["is_parameter"] and desorption["value"] == pytest.approx(prow["reverse barrier (S1 CO adsorption)"])
    # competitive adsorption survives; an absolute adsorption enthalpy does not
    assert rows["dH_CO* - dH_O2*"]["value"] == pytest.approx(prow["dH_CO* - dH_O2*"])
    assert "dH_CO*" not in rows and "dH_O*" not in rows
    # a barrier measured from the vanished O* is not a quantity of the reduced model
    assert "forward barrier (S4 surface reaction)" not in rows
    # the lumped step that exchanges CO and O2 on the saturated surface (S1 - S2)
    assert {1: 1, 2: -1} in readout.lumped_steps(child)
    for q, r in rows.items():
        if q in prow:
            assert r["value"] == pytest.approx(prow[q], abs=1e-9), q


def test_an_infinite_row_withholds_only_the_intervals_that_involve_it():
    """A parameter pinned at a bound has an infinite row; a quantity that does not
    involve it keeps its interval."""
    runs = _runs(41)
    parent = _model(_doc(), runs)
    cov = np.eye(parent.n_params)
    j = parent.names.index("log10A_k5")
    cov[j, :] = cov[:, j] = np.inf
    rows = {r["quantity"]: r for r in readout.readout(parent, _theta(parent), cov)}
    assert rows["dH_CO*"]["half_width_95"] is not None
    assert rows["logA_TS5"]["half_width_95"] is None           # it involves log10A_k5


def test_evaluate_defines_what_the_reduced_model_keeps_and_nothing_else():
    """An energy-diagram point: the parent defines every state; after vanish(O*)
    the O* state is not a quantity of the model, and CO*'s still is -- with the
    parent's value at the embedding point."""
    runs = _runs(41)
    parent = _model(_doc(), runs)
    (x, _doc0, before, rw), = _chain(runs, ("O*",))
    child = _model(rw.document, runs)
    cov_p, cov_c = np.eye(parent.n_params), np.eye(child.n_params)
    assert readout.evaluate(parent, _theta(parent), cov_p, {"dH_O*": 1.0})["defined"]
    assert not readout.evaluate(child, _theta(child), cov_c, {"dH_O*": 1.0})["defined"]
    co_p = readout.evaluate(parent, _theta(parent), cov_p, {"dH_CO*": 1.0})
    co_c = readout.evaluate(child, _theta(child), cov_c, {"dH_CO*": 1.0})
    assert co_c["defined"] and co_c["value"] == pytest.approx(co_p["value"], abs=1e-9)
