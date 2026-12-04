"""Species limits on a thermodynamic-closure mechanism (2026-09-30).

Every term carrying X^p scales by lambda^p, so each step's K scales by lambda to
X's net stoichiometry in that step and X cancels around the catalytic cycle: the
product closure fixes is unchanged, and the derived reverse follows in the
child's units. The test is the one every limit here is held to: the parent,
pushed along the limit's direction, converges onto the child.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from tcat_kinetics import data as _data              # noqa: E402
from tcat_kinetics import mechanism as mech_mod      # noqa: E402

from tcat_reduce import network                      # noqa: E402

SPECS = Path(__file__).resolve().parents[2] / "tcat-data-standard" / "examples"
CLOSURE = SPECS / "model-spec-co-ox-reversible.json"
pytestmark = pytest.mark.skipif(not CLOSURE.exists(), reason="spec examples not generated")

#: Invented round constants (log10): a CO-covered surface, O* and CO2* short-lived.
BASE = {"k1": 7.0, "k_1": 1.0, "k2": 5.0, "k_2": 1.0, "k3": 4.0, "k_3": 6.0,
        "k4": 5.5, "k5": 11.0, "k_5": 0.0}


def _run(n=301):
    co = 0.01 + 0.004 * np.tanh(4.0 * np.sin(np.arange(n) * 0.05))
    y = np.column_stack([co, np.full(n, 0.19), np.full(n, 0.001)])
    return _data.Run(label="T186", temperature_K=459.15, dt=0.05, y=y, observed=np.zeros(n))


def _predict(mech, log10: dict, run):
    # Backward Euler, named: the limit is a property of the discrete step, and under
    # it the gap goes to ZERO (measured 2026-09-30). Under SDIRK2 two effects of the
    # scheme remain: a 3.8e-3 (of peak) difference at row 2 only -- the first
    # second-order step after the backward-Euler start, never scored because every
    # window integrates a buffer first -- and, with the parent pushed to k_-3 ~ 1e18,
    # steps where the parent's SDIRK2 stage fails its certificate and is retaken by
    # backward Euler while the child's is not.
    from tcat_kinetics import integrate as it
    predict, _resid, _newton = _data._make_residual(mech, run, solver=it.BACKWARD_EULER_SOLVER)
    return np.asarray(predict(np.asarray([log10[n] for n in mech.constant_names] + [0.0])))


@pytest.mark.parametrize("species", ["*", "O*", "CO2*"])
def test_the_closure_parent_pushed_along_the_limit_converges_onto_the_child(species):
    doc = json.loads(CLOSURE.read_text("utf-8"))
    parent = mech_mod.from_document(doc)
    assert species in dict(network.vanishable_species(doc))
    rw = network.apply(doc, "vanish", (species,))
    child = mech_mod.from_document(rw.document)
    run = _run()
    target = _predict(child, rw.warm_start(BASE), run)
    direction = network.vanish_direction(doc, species)
    gaps = []
    for t in (2.0, 4.0, 6.0):
        pushed = {n: BASE[n] + t * direction.get(n, 0.0) for n in BASE}
        got = _predict(parent, pushed, run)
        gaps.append(float(np.max(np.abs(got[1:] - target[1:])) / np.max(np.abs(target))))
    assert gaps[1] < gaps[0] / 20 and gaps[2] < gaps[1] / 20, (species, gaps)


def test_the_derived_reverse_is_the_parents_scaled_by_the_reference():
    """vanish(*): k_-4 carries the site once, and the reference is k1, so the
    child's derived reverse is log10 k_-4 - log10 k1 of the parent."""
    from tcat_kinetics import thermo

    doc = json.loads(CLOSURE.read_text("utf-8"))
    parent = mech_mod.from_document(doc)
    rw = network.apply(doc, "vanish", ("*",))
    child = mech_mod.from_document(rw.document)
    warm = rw.warm_start(BASE)
    p = np.log10(np.asarray(thermo.closure_map(parent, 459.15).extend_log10(
        np.asarray([BASE[n] for n in parent.constant_names]))))[-1]
    c = np.log10(np.asarray(thermo.closure_map(child, 459.15).extend_log10(
        np.asarray([warm[n] for n in child.constant_names]))))[-1]
    assert c == pytest.approx(p - BASE["k1"], abs=1e-9)
