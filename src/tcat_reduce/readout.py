"""From a reduced JOINT fit back to elementary thermochemistry.

WHAT A SPECIES LIMIT MEANS, ELEMENTARILY. `vanish(X)` is the limit G_X -> +inf
with every transition state and every other species held fixed (for the vacancy,
the bare site's free energy: the saturated surface). A rate term's barrier is
measured from its reactants, so a term carrying theta_X^p speeds up as
exp(p dG_X / RT) while theta_X falls as exp(-dG_X / RT): the product is finite,
and every constant of the child is a difference of transition-state and species
energies in which G_X cancels. The same statement in the language of Campbell's
degree of thermodynamic rate control (Stegelmann, Andreasen & Campbell, JACS
2009): the observable does not respond to G_X, so X's degree of thermodynamic
rate control is zero -- which is what "the data is blind along this direction"
says, species by species. The energetic-span view (Kozuch & Shaik, Acc. Chem.
Res. 2011) is the steady-state special case: the rate depends on transition
states and on the intermediates that determine it, and a vanished species is not
one of those.

SO THE MAPPING BACK IS LINEAR AND EXACT. Each removed species contributes two
directions in the joint parameter space (`network.joint_limit_directions`: its
enthalpy and its entropy moving with every transition state fixed). An elementary
quantity -- any parameter, a reverse barrier, a reaction enthalpy, a difference of
adsorption enthalpies -- is a linear functional c on theta:

  * c annihilates every removed direction  ->  MEASURED: gauge-independent, with
    the interval c' Sigma c from the fit;
  * c has an enthalpy component along one  ->  it runs to +/- infinity with the
    limit, and the data BOUND it: the parent (the child with X restored) is
    scanned along X's direction until its residual crosses the F-form threshold,
    and the quantity is at least (or at most) its value there;
  * only an entropy component              ->  not measured at all.

The held gauge values are one representative of the limit and are reported as
such; nothing here reads them as measurements.
"""

from __future__ import annotations

import copy

import numpy as np

from tcat_kinetics import mechanism as mech_mod

from . import network

#: A coefficient below this along a removed direction counts as zero. The
#: directions are integer combinations of kJ/mol and J/(mol K) units, so a true
#: zero is exact and anything else is at least O(1e-3).
INVARIANCE_TOL = 1e-9

#: The bound scan, in kJ/mol along the limit's enthalpy direction. Starts where
#: the parent is already in the limit and walks back toward finite dG_X.
SCAN_START_KJ = 40.0
SCAN_STEP_KJ = 10.0
SCAN_MIN_KJ = -300.0
BISECTIONS = 8


def removed_directions(document: dict) -> dict[str, tuple[dict, dict]]:
    """Per vanished species: its (enthalpy, entropy) limit directions on the
    document with THAT species restored and every other one still vanished."""
    out = {}
    for entry in document["mechanism"].get("quasi_steady", []):
        restored = copy.deepcopy(document)
        restored["mechanism"]["quasi_steady"] = [
            e for e in restored["mechanism"]["quasi_steady"] if e["species"] != entry["species"]]
        if not restored["mechanism"]["quasi_steady"]:
            del restored["mechanism"]["quasi_steady"]
        out[entry["species"]] = network.joint_limit_directions(restored, entry["species"])
    return out


def restored_document(document: dict, species: str) -> dict:
    """The child with one species brought back: the parent of that limit."""
    restored = copy.deepcopy(document)
    restored["mechanism"]["quasi_steady"] = [
        e for e in restored["mechanism"]["quasi_steady"] if e["species"] != species]
    if not restored["mechanism"]["quasi_steady"]:
        del restored["mechanism"]["quasi_steady"]
    return restored


def quantities(model) -> list[tuple[str, dict[str, float], str]]:
    """The elementary quantities worth reading: (label, coefficients by name, unit).

    Every fitted parameter; every pair DIFFERENCE of adsorption enthalpies and
    entropies (on a saturated surface these are what competitive adsorption
    measures); and, for each step whose gas terms cancel in the parent frame
    (every step but the one carrying the overall reaction), the reverse barrier
    Ea_-i = Ea_i - dH_rxn,i and the reaction enthalpy and entropy -- the
    desorption barrier of an adsorption step, for instance.
    """
    names = list(model.names)
    out = []
    for n in names:
        if n == "log10_scale":
            continue
        unit = ("kJ/mol" if n.startswith(("Ea_", "dH_", "dHact_"))
                else "J/(mol K)" if n.startswith(("dS_", "dSact_")) else "decades")
        out.append((n, {n: 1.0}, unit))
    ads = list(model.mech.adsorbates)
    for i, a in enumerate(ads):
        for b in ads[i + 1:]:
            out.append((f"dH_{a} - dH_{b}", {f"dH_{a}": 1.0, f"dH_{b}": -1.0}, "kJ/mol"))
            out.append((f"dS_{a} - dS_{b}", {f"dS_{a}": 1.0, f"dS_{b}": -1.0}, "J/(mol K)"))
    structure = model.structure if model.structure is not None else model.mech
    kinetic = model.kinetic_positions or tuple(range(len(structure.steps)))
    for s_pos in kinetic:
        step = structure.steps[s_pos]
        if not np.allclose(model.gas_terms[:, s_pos], 0.0, atol=1e-6):
            continue                  # the overall-reaction step: needs the gas enthalpy
        row = model.ads_stoich[s_pos]
        dh = {f"dH_{ads[a]}": float(row[a]) for a in range(len(ads)) if row[a]}
        ds = {f"dS_{ads[a]}": float(row[a]) for a in range(len(ads)) if row[a]}
        label = step["name"]
        out.append((f"dH_rxn({label})", dict(dh), "kJ/mol"))
        out.append((f"dS_rxn({label})", dict(ds), "J/(mol K)"))
        k = structure.constant_names[step["forward_index"]]
        barrier = f"Ea_{k}" if f"Ea_{k}" in names else f"dHact_{k}"
        rev = {barrier: 1.0}
        for n, v in dh.items():
            rev[n] = rev.get(n, 0.0) - v
        out.append((f"reverse barrier({label})", rev, "kJ/mol"))
    return out


def _dot(c: dict, d: dict) -> float:
    return float(sum(v * d.get(n, 0.0) for n, v in c.items()))


def limit_bounds(model, theta, *, level: float = 0.95) -> dict[str, dict]:
    """How far along each vanished species' direction the data let the parent go.

    The parent of `vanish(X)` is the child with X restored (its own pair free
    again). Along X's enthalpy direction from the child's point, t = +inf IS the
    child; walking t down, the parent's residual eventually exceeds the F-form
    threshold (one direction, n_eff from the child's own residual) against the
    child's. Everything with a positive enthalpy component along the direction
    is then at least its value at t_min, everything negative at most. A SCAN
    at the child's other parameters, not a profile: conditional, and labelled.
    """
    import jax.numpy as jnp
    from tcat_fit import threshold as _threshold
    from tcat_kinetics.thermo_model import build_from_spec

    from .score import joint_residual_fn

    child_fn = joint_residual_fn(model)
    r_child = np.asarray(child_fn(jnp.asarray(theta)))
    rss_child = float(r_child @ r_child)
    n_eff = _threshold.effective_n([r_child])
    gate = _threshold.f_form_threshold(n_eff, int(model.n_free), n_removed=1, level=level)
    directions = removed_directions(model.mech.document)
    out = {}
    for species, (dh, _ds) in directions.items():
        doc = restored_document(model.mech.document, species)
        parent = build_from_spec(mech_mod.from_document(doc), model.runs)
        fn = joint_residual_fn(parent)
        step = np.zeros(len(parent.names))
        for n, v in dh.items():
            step[list(parent.names).index(n)] = v
        base = np.asarray([dict(zip(model.names, theta))[n] for n in parent.names])

        def ratio(t):
            r = np.asarray(fn(jnp.asarray(base + t * step)))
            return float(r @ r) / rss_child if np.isfinite(r).all() else float("inf")

        t_hi = SCAN_START_KJ
        at_start = ratio(t_hi)
        record = {"gate": gate, "ratio_at_start": at_start, "start_kJ": t_hi,
                  "direction": dh, "note": "a scan at the child's other parameters, not a profile"}
        if not at_start <= gate:
            record.update(t_min_kJ=None, note=record["note"] + "; the parent at the scan's "
                          "start does not reproduce the child, so no bound is reported")
            out[species] = record
            continue
        t_lo, found = t_hi, False
        while t_lo > SCAN_MIN_KJ:
            t_next = t_lo - SCAN_STEP_KJ
            if not ratio(t_next) <= gate:
                found = True
                lo, hi = t_next, t_lo
                break
            t_lo = t_next
        if not found:
            record.update(t_min_kJ=None, note=record["note"] + f"; within the gate down to "
                          f"{SCAN_MIN_KJ:.0f} kJ/mol: the data bound nothing along this limit")
            out[species] = record
            continue
        for _ in range(BISECTIONS):
            mid = 0.5 * (lo + hi)
            if ratio(mid) <= gate:
                hi = mid
            else:
                lo = mid
        record.update(t_min_kJ=float(hi), ratio_at_t_min=ratio(hi))
        out[species] = record
    return out


def readout(model, theta, covariance, *, bounds: dict | None = None) -> list[dict]:
    """Classify every elementary quantity against the removed directions.

    Each row: `quantity`, `unit`, `value` (at the child's point; for a quantity
    that moves this value is the gauge's, not the data's), `status` in
    {"measured", "bounded", "not measured"}, `half_width_95` for a measured
    one, `bound` ({"side": ">=" | "<=", "value", "species"}) for a bounded one,
    and `moves_with` naming the limits it moves along.
    """
    theta = np.asarray(theta, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    index = {n: i for i, n in enumerate(model.names)}
    directions = removed_directions(model.mech.document)
    bounds = bounds or {}
    rows = []
    for label, coeffs, unit in quantities(model):
        c = np.zeros(len(model.names))
        for n, v in coeffs.items():
            c[index[n]] = v
        value = float(c @ theta)
        moves = {sp: (_dot(coeffs, dh), _dot(coeffs, ds)) for sp, (dh, ds) in directions.items()}
        moving = {sp: m for sp, m in moves.items()
                  if abs(m[0]) > INVARIANCE_TOL or abs(m[1]) > INVARIANCE_TOL}
        row = {"quantity": label, "unit": unit, "value": value,
               "moves_with": sorted(moving), "held": [n for n in coeffs if n in model.held]}
        if not moving:
            var = float(c @ cov @ c) if np.isfinite(cov).all() else float("nan")
            row.update(status="measured",
                       half_width_95=1.96 * np.sqrt(var) if np.isfinite(var) and var >= 0 else None)
        else:
            enthalpic = {sp: m[0] for sp, m in moving.items() if abs(m[0]) > INVARIANCE_TOL}
            if len(moving) == 1 and len(enthalpic) == 1:
                (sp, ch), = enthalpic.items()
                b = bounds.get(sp) or {}
                t_min = b.get("t_min_kJ")
                if t_min is not None:
                    row.update(status="bounded", bound={
                        "species": sp, "side": ">=" if ch > 0 else "<=",
                        "value": value + ch * t_min})
                else:
                    row.update(status="not measured",
                               why=f"moves along vanish({sp}); no bound from the scan")
            else:
                row.update(status="not measured",
                           why="moves along " + ", ".join(f"vanish({s})" for s in sorted(moving))
                               + (" (entropy only)" if not enthalpic else ""))
        rows.append(row)
    return rows
