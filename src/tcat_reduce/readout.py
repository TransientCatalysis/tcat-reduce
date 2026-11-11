"""A reduced JOINT fit, read as an energy landscape.

A species limit takes a coverage to zero because the species' depletion outruns
its generation. In a thermodynamically consistent model that means the species
sits high relative to the transition states around it -- lowering its barriers
alone would speed its regeneration through the same steps just as much -- and the
reduced model never needs its energy, exactly as a Briggs-Haldane rate law never
needs its intermediate's. So the reduced model is written on the landscape
(`tcat_kinetics.thermo_model._build_quasi_steady`): one (enthalpy, prefactor)
pair per transition state, one (dH, dS) pair per adsorbate that remains, and on a
saturated surface every surface energy read against the most abundant surface
intermediate.

Every quantity a chemist reads off an energy diagram is then a linear function of
those parameters, with an interval from the fit's covariance, whenever it involves
only states that still exist:

  * a step's forward barrier, when no reactant has vanished;
  * its reverse barrier -- a desorption barrier for an adsorption step -- when no
    product has;
  * its reaction enthalpy and entropy, when neither side has;
  * the reaction enthalpy and entropy of every LUMPED step: a combination of
    steps in which every vanished species (the free site included, once it has
    vanished) cancels, the Briggs-Haldane lump being the simplest;
  * differences of adsorption enthalpies and entropies.

A quantity that needs a vanished species' energy is not a quantity of the reduced
model, and it is simply not reported: the data said the species is too unstable
(too quickly depleted) to matter, and nothing more.

For context: Campbell's degree of thermodynamic rate control is zero for such a
species (Stegelmann, Andreasen & Campbell, JACS 2009), and in the energetic-span
picture (Kozuch & Shaik, Acc. Chem. Res. 2011) the rate depends on transition
states and the intermediates that determine it -- the coordinates here.
"""

from __future__ import annotations

import numpy as np
import sympy as sp

#: A coefficient below this along a removed direction counts as zero: the
#: directions are small-integer combinations, so a true zero is exact.
INVARIANCE_TOL = 1e-9


def _vanished(model) -> list[str]:
    return [q["species"] for q in model.mech.quasi_steady]


def lumped_steps(model) -> list[dict[int, int]]:
    """Integer combinations of steps in which every vanished species cancels.

    The null space of the vanished species' stoichiometry, in integers: for a
    one-source one-sink intermediate it is the Briggs-Haldane lump (source +
    sink); for O* made by `O2* + * -> 2 O*` and consumed by `CO* + O* -> ...`
    it is S3 + 2 S4. Steps that carry no vanished species are left out (they
    are reported on their own)."""
    structure = model.structure if model.structure is not None else model.mech
    vanished = _vanished(model)
    if not vanished:
        return []
    ads = list(structure.adsorbates)
    rows = []
    for x in vanished:
        row = []
        for step in structure.steps:
            if x == "*":
                row.append(step["sites_right"] - step["sites_left"])
            else:
                a = ads.index(x)
                row.append(step["products"].get(a, 0) - step["reactants"].get(a, 0))
        rows.append(row)
    touched = [j for j in range(len(structure.steps)) if any(r[j] for r in rows)]
    if not touched:
        return []
    matrix = sp.Matrix([[r[j] for j in touched] for r in rows])
    out = []
    for vec in matrix.nullspace():
        denom = sp.ilcm(*[sp.fraction(v)[1] for v in vec]) if vec else 1
        ints = [int(v * denom) for v in vec]
        g = int(np.gcd.reduce([abs(i) for i in ints if i])) or 1
        ints = [i // g for i in ints]
        if sum(1 for i in ints if i) < 2:
            continue
        if next(i for i in ints if i) < 0:
            ints = [-i for i in ints]
        out.append({structure.steps[touched[k]]["step_number"]: ints[k]
                    for k in range(len(ints)) if ints[k]})
    return out


def quantities(model) -> list[tuple[str, np.ndarray, str]]:
    """(label, Psi coefficients, unit) for every candidate quantity, over the
    structure's FULL landscape Psi; `readout` keeps the ones the reduced model
    defines."""
    from tcat_kinetics.thermo_model import landscape_frame

    inner = model.inner if model.inner is not None else model
    frame = landscape_frame(inner, [])
    psi = list(frame["psi_names"])
    index = {n: i for i, n in enumerate(psi)}
    structure = inner.mech
    ads = list(structure.adsorbates)
    kinetic = inner.kinetic_positions or tuple(range(len(structure.steps)))
    tst = inner.parameterisation == "tst-detailed-balance"
    ln10_r = 2.302585092994046 * structure.gas_constant
    out = []

    def vec(coeffs):
        v = np.zeros(len(psi))
        for n, c in coeffs.items():
            v[index[n]] += c
        return v

    for n in psi:
        if n == "log10_scale":
            continue
        unit = ("kJ/mol" if n.startswith(("H_TS", "dH_", "Ea_", "dHact_")) else
                "J/(mol K)" if n.startswith(("dS_", "S_TS", "dSact_")) else "decades")
        out.append((n, vec({n: 1.0}), unit))
    for i, a in enumerate(ads):
        for b in ads[i + 1:]:
            out.append((f"dH_{a} - dH_{b}", vec({f"dH_{a}": 1.0, f"dH_{b}": -1.0}), "kJ/mol"))
            out.append((f"dS_{a} - dS_{b}", vec({f"dS_{a}": 1.0, f"dS_{b}": -1.0}), "J/(mol K)"))
    by_number = {}
    for s_pos, pos in enumerate(kinetic):
        step = structure.steps[pos]
        number = step["step_number"]
        by_number[number] = (s_pos, step)
        gas_cancels = np.allclose(inner.gas_terms[:, pos], 0.0, atol=1e-6) if inner.gas_terms.size else True
        h_ts = f"H_TS{number}"
        reac = {f"dH_{ads[a]}": -float(nu) for a, nu in step["reactants"].items()}
        prod = {f"dH_{ads[a]}": -float(nu) for a, nu in step["products"].items()}
        out.append((f"forward barrier ({step['name']})", vec({h_ts: 1.0, **reac}), "kJ/mol"))
        if gas_cancels:
            out.append((f"reverse barrier ({step['name']})", vec({h_ts: 1.0, **prod}), "kJ/mol"))
            rxn_h = {n: -v for n, v in prod.items()}
            for n, v in reac.items():
                rxn_h[n] = rxn_h.get(n, 0.0) + v
            rxn_s = {n.replace("dH_", "dS_"): v for n, v in rxn_h.items()}
            out.append((f"reaction enthalpy ({step['name']})", vec(rxn_h), "kJ/mol"))
            out.append((f"reaction entropy ({step['name']})", vec(rxn_s), "J/(mol K)"))
    for combo in lumped_steps(model):
        label = " + ".join(f"{c if c != 1 else ''}S{n}" for n, c in combo.items()).replace("+ -", "- ")
        gas = sum(c * inner.gas_terms[:, kinetic[by_number[n][0]]] for n, c in combo.items()) \
            if inner.gas_terms.size else np.zeros(1)
        h, s_ = {}, {}
        for n, c in combo.items():
            _s_pos, step = by_number[n]
            for a, nu in step["products"].items():
                h[f"dH_{ads[a]}"] = h.get(f"dH_{ads[a]}", 0.0) + c * nu
                s_[f"dS_{ads[a]}"] = s_.get(f"dS_{ads[a]}", 0.0) + c * nu
            for a, nu in step["reactants"].items():
                h[f"dH_{ads[a]}"] = h.get(f"dH_{ads[a]}", 0.0) - c * nu
                s_[f"dS_{ads[a]}"] = s_.get(f"dS_{ads[a]}", 0.0) - c * nu
        note = "" if np.allclose(gas, 0.0, atol=1e-6) else ", surface part (the gas-phase overall reaction adds to it)"
        out.append((f"lumped reaction enthalpy ({label}){note}", vec(h), "kJ/mol"))
        out.append((f"lumped reaction entropy ({label}){note}", vec(s_), "J/(mol K)"))
    return out


def readout(model, theta, covariance) -> list[dict]:
    """Every quantity the REDUCED model defines, with its value and 95 % half-width.

    A quantity is defined when its Psi coefficients annihilate every direction a
    limit removed; its value is then the same at every point of the limit's
    equivalence class, and its variance is c' Sigma c on the model's own
    parameters. Rows: `quantity`, `unit`, `value`, `half_width_95`,
    `is_parameter` (a coordinate of the fit itself)."""
    theta = np.asarray(theta, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if model.inner is None:
        select = np.eye(len(model.names))
        removed = np.zeros((len(model.names), 0))
    else:
        select, removed = model.psi_select, model.removed
    from tcat_kinetics.thermo_model import landscape_frame

    inner = model.inner if model.inner is not None else model
    psi_matrix = landscape_frame(inner, [])["psi_matrix"]
    # Psi at the child's point (any member of the equivalence class will do)
    psi_point = psi_matrix @ model.to_structure(theta) if model.inner is not None else psi_matrix @ theta
    rows = []
    for label, c_psi, unit in quantities(model):
        if removed.shape[1] and np.max(np.abs(c_psi @ removed)) > INVARIANCE_TOL:
            continue                          # needs a vanished species' energy
        # the functional on the model's own parameters: Psi = select @ theta + removed @ t
        c_theta = select.T @ c_psi if model.inner is not None else psi_matrix.T @ c_psi
        value = float(c_psi @ psi_point)
        # Only the entries this quantity involves: a parameter pinned at a bound has an
        # infinite row, and reading the whole matrix let that one row erase every
        # interval in the table, including those of quantities it does not touch
        # (met 2026-09-30: a whole table of quantities, none with an interval).
        nz = np.flatnonzero(np.abs(c_theta) > 0)
        sub = cov[np.ix_(nz, nz)]
        var = float(c_theta[nz] @ sub @ c_theta[nz]) if nz.size and np.isfinite(sub).all() else float("nan")
        rows.append({"quantity": label, "unit": unit, "value": value,
                     "half_width_95": 1.96 * np.sqrt(var) if np.isfinite(var) and var >= 0 else None,
                     "is_parameter": bool(np.count_nonzero(c_theta) == 1 and np.isclose(np.abs(c_theta).max(), 1.0))})
    return rows


def evaluate(model, theta, covariance, coeffs: dict, offset: float = 0.0) -> dict:
    """Any linear combination of the landscape coordinates (`coeffs` over the full
    landscape's names: H_TS{n}, S_TS{n} or logA_TS{n}, dH_{a}, dS_{a}), with its
    95 % half-width, and whether the reduced model DEFINES it -- the same rule as
    `readout`: its coefficients must annihilate every direction a limit removed.
    What an energy diagram is drawn from; `offset` carries a gas-phase term."""
    from tcat_kinetics.thermo_model import landscape_frame

    inner = model.inner if model.inner is not None else model
    frame = landscape_frame(inner, [])
    psi = list(frame["psi_names"])
    c_psi = np.zeros(len(psi))
    for name, c in coeffs.items():
        c_psi[psi.index(name)] += float(c)
    theta = np.asarray(theta, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    if model.inner is None:
        c_theta = frame["psi_matrix"].T @ c_psi
        psi_point = frame["psi_matrix"] @ theta
        defined = True
    else:
        defined = not (model.removed.shape[1] and np.max(np.abs(c_psi @ model.removed)) > INVARIANCE_TOL)
        c_theta = model.psi_select.T @ c_psi
        psi_point = frame["psi_matrix"] @ model.to_structure(theta)
    if not defined:
        return {"defined": False, "value": float("nan"), "half_width_95": None}
    nz = np.flatnonzero(np.abs(c_theta) > 0)
    sub = cov[np.ix_(nz, nz)]
    var = float(c_theta[nz] @ sub @ c_theta[nz]) if nz.size and np.isfinite(sub).all() else float("nan")
    return {"defined": True, "value": float(c_psi @ psi_point) + offset,
            "half_width_95": 1.96 * np.sqrt(var) if np.isfinite(var) and var >= 0 else None}
