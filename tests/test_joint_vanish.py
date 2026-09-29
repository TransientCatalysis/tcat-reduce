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


def _theta(model):
    return np.array([VALUES[n] for n in model.names])


def _production(model, theta):
    integrate, production = it.compile_integrator(model.mech)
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


def test_a_joint_vanish_holds_its_pair_and_removes_two_free_parameters():
    runs = _runs(41)
    (x, _doc0, before, rw), = _chain(runs, ("CO2*",))
    child = _model(rw.document, runs)
    assert rw.document["mechanism"]["quasi_steady"][0]["gauge"] == {"dH_CO2*": -20.0, "dS_CO2*": -100.0}
    assert child.held == {"dH_CO2*": -20.0, "dS_CO2*": -100.0}
    assert before.n_free - child.n_free == 2 and rw.n_removed == 2
    # the least-crowded reference: CO2* -> CO2 + *, not CO2* + * -> CO* + O*
    assert rw.document["mechanism"]["quasi_steady"][0]["reference"] == {"step": 5, "direction": "forward"}


def test_the_vacancy_gauge_is_the_reference_terms_prefactor_and_barrier():
    runs = _runs(41)
    steps = _chain(runs, ("CO2*", "*"))
    gauge = steps[1][3].document["mechanism"]["quasi_steady"][1]["gauge"]
    assert gauge == {"log10A_k1": 7.0, "Ea_k1": 5.0}


def test_the_childs_constants_do_not_move_along_its_limit_and_the_parents_do():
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
        k_parent_0 = np.asarray(before.log10_constants(jnp.asarray(base), T, before.gas_terms[0]))
        k_parent_t = np.asarray(before.log10_constants(jnp.asarray(base + 30.0 * step), T, before.gas_terms[0]))
        assert not np.allclose(k_parent_0, k_parent_t)
        # the child's constants, recomputed from the MOVED parent, are unchanged
        moved = dict(zip(before.names, base + 30.0 * step))
        moved.update(child.held)          # the gauge stays where the child holds it
        rw2 = network.apply(doc, "vanish", (x,), parent_values=dict(zip(before.names, base + 30.0 * step)))
        child_moved = _model(rw2.document, runs)
        k_moved = np.asarray(child_moved.log10_constants(
            jnp.asarray(np.array([dict(zip(before.names, base + 30.0 * step))[n] for n in child_moved.names])),
            T, child_moved.gas_terms[0]))
        assert np.allclose(k_moved, k_child, atol=1e-9), x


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


def test_the_readout_measures_what_the_limits_leave_and_nothing_they_move():
    runs = _runs(41)
    steps = _chain(runs)
    child = _model(steps[-1][3].document, runs)
    theta = _theta(child)
    rows = {r["quantity"]: r for r in readout.readout(child, theta, np.eye(len(theta)))}
    # the vanished adsorbates' own thermochemistry is the gauge: not measured
    for name in ("dH_O*", "dS_O*", "dH_CO2*", "dS_CO2*"):
        assert rows[name]["status"] == "not measured", name
    # on a saturated surface every adsorption enthalpy moves with the limit ...
    assert "*" in rows["dH_CO*"]["moves_with"] and rows["dH_CO*"]["status"] != "measured"
    # ... and what competitive adsorption measures does not
    assert rows["dH_CO* - dH_O2*"]["status"] == "measured"
    assert rows["dS_CO* - dS_O2*"]["status"] == "measured"
    # the desorption barrier of CO (TS relative to CO*) survives every limit
    desorption = next(r for q, r in rows.items() if q.startswith("reverse barrier(S1"))
    assert desorption["status"] == "measured"
    assert desorption["half_width_95"] == pytest.approx(1.96 * np.sqrt(2.0))   # Ea_k1 - dH_CO*, unit cov
