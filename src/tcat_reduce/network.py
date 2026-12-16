"""The editing layer: rewriting a model-spec's step network under a limit.

The hub's declaration of `tcat-reduce` named this as the piece with no owner --
"`model-spec` carries the step network as data but nothing manipulates it
programmatically; a reduction must be able to rewrite a mechanism, not merely
annotate one." This module is that layer. It takes a model-spec DOCUMENT and a
move and returns a `Rewrite`: the child document, the one-line derivation, and
the bookkeeping a warm start needs (which parent constants carry over under
which names, which are gone, which are new).

Three moves, each a LIMIT of the parent rather than an approximation of it --
that is the Manifold Boundary property (Transtrum & Qiu 2014, 2016), and it is
what makes the child comparable with the parent through the same fitter:

    (no irreversible move: k_-i -> 0 breaks thermodynamic closure; `make_irreversible`
     below is a fixture helper for specifications written that way by hand)
    equilibrate(i)    k_i, k_-i -> inf at fixed K_i    the step becomes an algebraic
                                                       constraint; when it joins two
                                                       adsorbates this IS species
                                                       pooling (Radulescu et al. 2012)
    merge(i, j)       k_j -> inf, X the intermediate    X is quasi-steady at zero and
                      produced only by i, consumed      steps i and j become one
                      only by irreversible j
    lump(i, j)        K_i -> 0, k_j -> inf at fixed      X, produced by EQUILIBRATED i and
                      product K_i k_j                    consumed only by irreversible j, is
                                                         removed; one step with rate
                                                         ~ theta_*^(sites released by i)
                                                         carrying the product as its constant

They are Maiwald et al. 2016's reduction classes for a mass-action network. The
fourth ("remove the step", k_i -> 0 alone) is not a move here: the child would
lose a route rather than a parameter, which is a different kind of claim.

Sympy's role is DOCUMENTATION AND CERTIFICATION, not integration. For a
quasi-equilibrated step it solves the equilibrium relations plus the site
balance for the eliminated coverages and substitutes them into the slow steps,
which is the Langmuir-Hinshelwood form a reader expects to see beside the
constraint; the JAX integrator solves the same relations as a DAE, and a test
checks the two agree. Nothing here imports the SDK or knows an artifact id:
`derived_from` is the caller's to fill, because only the caller holds the
parent's artifact reference.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp

from tcat_kinetics import mechanism as mech_mod

MOVES = ("equilibrate", "merge", "lump", "qss", "vanish")

_NAME = re.compile(r"^(k|k_|K|Q)(\d+)([a-z]?)(')?$")

#: The mark of a constant a reduction has MODIFIED -- a combination of the
#: parent's under the step's name (PI, 2026-09-29): k2' = k2 / k1.
PRIME = "'"


def _keep_prime(old: str, new: str | None) -> str | None:
    """A renumbered constant keeps its prime: renumbering is not modification."""
    if new is None or not old.endswith(PRIME) or new.endswith(PRIME):
        return new
    return new + PRIME


def constant_step(name: str) -> tuple[int, str] | None:
    """`k3` -> (3, 'forward'); `k_3` -> (3, 'reverse'); `K3` -> (3, 'equilibrium');
    `Q4a` -> (4, 'denominator'). A prime (a modified constant, `k2'`) is allowed and
    does not change the reading."""
    m = _NAME.match(name)
    if not m:
        return None
    kind = {"k": "forward", "k_": "reverse", "K": "equilibrium", "Q": "denominator"}[m.group(1)]
    if kind != "denominator" and m.group(3):
        return None
    return int(m.group(2)), kind


@dataclass(frozen=True)
class Rewrite:
    """One reduction applied to one parent document.

    `renamed` maps every parent constant that survives to its child name (most
    map to themselves; after a merge the later steps renumber). `removed` are
    parent names with no child counterpart; `added` are child names with no
    parent counterpart. `n_removed` is the net parameter count the move costs,
    which is the F-form gate's numerator degrees of freedom.
    """

    move: str
    steps: tuple[int, ...]
    document: dict
    derivation: str
    removed: tuple[str, ...]
    added: tuple[str, ...]
    renamed: dict[str, str]
    #: sympy-rendered equilibrium relations of every equilibrated step in the
    #: CHILD, and the eliminated coverages / slow-step rate laws where sympy
    #: could solve them in closed form. Prose for the report; the DAE is the
    #: machine form.
    relations: tuple[str, ...] = ()
    eliminated: dict[str, str] = field(default_factory=dict)
    rate_law: dict[str, str] = field(default_factory=dict)
    #: Child constants that are a LOG-LINEAR combination of the parent's under
    #: the same name: ``{child: {parent: coefficient}}``. `vanish` writes it (a
    #: scaled constant is k / k_ref^p, same name, different quantity); every
    #: other move leaves it empty.
    linear: dict[str, dict[str, float]] = field(default_factory=dict)

    @property
    def n_removed(self) -> int:
        return len(self.removed) - len(self.added)

    def warm_start(self, parent_log10: dict[str, float]) -> dict[str, float]:
        """The child's constants at the parent's optimum -- the embedding point.

        A surviving constant keeps its value under its child name; an equilibrium
        constant is the parent's log10 ratio. At this point the child reproduces
        the parent's residual in the limit, which is what lets a refit measure
        what the limit COSTS rather than where a cold multistart happened to land.
        """
        out = {child: float(parent_log10[parent]) for parent, child in self.renamed.items()}
        for child, combination in self.linear.items():
            out[child] = float(sum(c * float(parent_log10[n]) for n, c in combination.items()))
        for name in self.added:
            step, kind = constant_step(name)
            if kind == "equilibrium":
                out[name] = float(parent_log10[f"k{step}"]) - float(parent_log10[f"k_{step}"])
            elif self.move == "lump":
                producer, consumer = self.steps
                out[name] = (float(parent_log10[f"K{producer}"])
                             + float(parent_log10[f"k{consumer}"]))
            elif self.move == "qss" and kind == "denominator":
                producer, consumer = self.steps
                out[name] = (float(parent_log10[f"k_{producer}"])
                             - float(parent_log10[f"k{consumer}"]))
            elif self.move == "qss" and kind == "reverse":
                # the lumped reverse: k_-p k_-j / k_j (reversible Briggs-Haldane)
                producer, consumer = self.steps
                out[name] = (float(parent_log10[f"k_{producer}"])
                             + float(parent_log10[f"k_{consumer}"])
                             - float(parent_log10[f"k{consumer}"]))
        return out


# ------------------------------------------------------------------ helpers

def _steps(document: dict) -> list[dict]:
    return document["mechanism"]["steps"]


def _step(document: dict, number: int) -> dict:
    steps = _steps(document)
    if not 1 <= number <= len(steps):
        raise ValueError(f"step {number} does not exist; the mechanism has {len(steps)} steps")
    return steps[number - 1]


def is_joint(document: dict) -> bool:
    """A specification fitted JOINTLY across temperature declares physical
    parameters ((log10A, Ea) or (dS#, dH#) per step, (dH, dS) per adsorbate)
    instead of rate constants; its `free_parameters` are rewritten by a
    different rule (`joint_free_parameters`)."""
    return bool(document.get("thermodynamics"))


_PHYSICAL_STEP = re.compile(r"^(log10A|Ea|dSact|dHact)_(k\d+'?)$")
_PHYSICAL_ADS = re.compile(r"^(dH|dS)_(.+\*)$")


def joint_free_parameters(document: dict, child_name, *, dropped_adsorbates=(),
                          q_names=()) -> list[dict]:
    """The child's physical parameter list under one move.

    A step's (prefactor, barrier) pair follows the step's forward constant
    through `child_name` (renamed with the step, dropped when the step lost its
    kinetics -- equilibrated, or merged away); an adsorbate's (dH, dS) pair is
    dropped with the adsorbate; a Briggs-Haldane constant Q gets its own
    (dH_Q, dS_Q) pair, bounds left to the model's defaults. An equilibrated
    step adds NOTHING: its K is the fitted thermochemistry, which is the point.
    """
    out = []
    for entry in document.get("free_parameters", []):
        name = entry["name"]
        m = _PHYSICAL_STEP.match(name)
        if m:
            new = child_name(m.group(2))
            if new is None:
                continue
            entry = copy.deepcopy(entry)
            entry["name"] = f"{m.group(1)}_{new}"
            out.append(entry)
            continue
        m = _PHYSICAL_ADS.match(name)
        if m and m.group(2) in dropped_adsorbates:
            continue
        out.append(copy.deepcopy(entry))
    for q in q_names:
        out.append({"name": f"dH_{q}",
                    "description": f"enthalpy of the Briggs-Haldane ratio {q} (a barrier difference)"})
        out.append({"name": f"dS_{q}",
                    "description": f"entropy of the Briggs-Haldane ratio {q}"})
    return out


def _declared(document: dict) -> dict[str, dict]:
    return {p["name"]: p for p in document.get("free_parameters", [])}


#: `extensions` key holding the box on the ORIGINAL (structure) parameters that a
#: joint child's landscape coordinates are the image of. Written by `vanish`; read
#: by the next rung's `vanish`, whose parent document carries landscape names only.
INNER_BOUNDS_KEY = "inner_bounds"


def _inner_model(document: dict):
    """The structure model under a joint specification's species limits, with the
    default box -- the `inner` that `thermo_model.landscape_frame` maps from."""
    from tcat_kinetics.thermo_model import build as _build_joint

    doc = mech_mod.strip_quasi_steady(document)
    block = doc["thermodynamics"]
    return _build_joint(mech_mod.from_document(doc), (), block["gas_parents"],
                        parameterisation=block["parameterisation"])


def inner_bounds(document: dict) -> dict[str, list[float]]:
    """The box a joint document asserts on its ORIGINAL parameters, by name.

    A document with no species limit declares them directly in `free_parameters`;
    a landscape child carries them in `extensions.inner_bounds`, because its own
    `free_parameters` are coordinates that MIX them (a transition state read from
    its reactants' gas parents), and the image of the box cannot be recovered from
    the coordinates' interval hulls. A landscape child written before this key
    existed carries none, and the default box stands, as it always did.
    """
    carried = (document.get("extensions") or {}).get(INNER_BOUNDS_KEY)
    if carried is not None:
        return {n: [float(b[0]), float(b[1])] for n, b in carried.items()}
    if document["mechanism"].get("quasi_steady"):
        return {}
    return {p["name"]: [float(p["bounds"][0]), float(p["bounds"][1])]
            for p in document.get("free_parameters", []) if p.get("bounds")}


def landscape_boxes(document: dict, bounds: dict) -> tuple[tuple[str, ...], dict]:
    """A joint quasi-steady document's coordinates and their boxes: the IMAGE of
    the structure model's box NARROWED BY `bounds` (PI, 2026-09-30: bounds on the
    original parameters survive onto the reduced ones).

    `thermo_model.landscape_names` maps the DEFAULT box, so before 2026-12-16 a
    vanish child lost every bound its parent declared -- spec bounds and, since
    tcat-fit 0.3.0, bounds passed at fit time -- unnoticed because the example
    specifications declare the defaults.
    """
    import dataclasses

    from tcat_kinetics.thermo_model import landscape_frame

    inner = _inner_model(document)
    lower, upper = np.asarray(inner.lower, dtype=float).copy(), np.asarray(inner.upper, dtype=float).copy()
    names = list(inner.names)
    for name, (lo, hi) in bounds.items():
        if name not in names:
            # an earlier step move (equilibrate, merge, lump) removed the parameter;
            # names passed by a user are checked against the model where they enter
            # (cli._evidence_bounds), never here
            continue
        j = names.index(name)
        lower[j], upper[j] = float(lo), float(hi)
    inner = dataclasses.replace(inner, lower=lower, upper=upper)
    frame = landscape_frame(inner, copy.deepcopy(document["mechanism"].get("quasi_steady", [])))
    return frame["names"], {n: (float(lo), float(hi))
                            for n, lo, hi in zip(frame["names"], frame["lower"], frame["upper"])}


def _strip_lineage(child: dict) -> None:
    """Fields the CALLER owns. The parent's are wrong on the child, and leaving
    them in place would make a child claim its grandparent's derivation."""
    for key in ("derived_from", "derivation", "provenance"):
        child.pop(key, None)
    if "extensions" in child:
        child["extensions"].pop("artifact_id", None)
        if not child["extensions"]:
            del child["extensions"]


def record_lineage(child: dict, renamed: dict, added: dict) -> None:
    """Write `extensions.parameter_lineage`: how each child constant relates to
    the parent's -- `{"kind": "same"|"ratio"|"product", "of": [...]}`.

    Unhashed (extensions is the designated prose slot) and ignored by
    validation; read by `tcat-fit`'s anchor seeding so a child starts at the
    EMBEDDING POINT under any move. Found necessary on a measured ladder: a
    lumped constant had no rule, was seeded at its lower bound, and the
    anchored refit landed at a negative R2 while the tool's own scoring fit sat
    at the parent's residual.
    """
    lineage = {}
    for parent_name, child_name in renamed.items():
        lineage[child_name] = {"kind": "same", "of": [parent_name]}
    lineage.update(added)
    child.setdefault("extensions", {})["parameter_lineage"] = lineage


def _lineage_linear(rule: dict) -> dict[str, float] | None:
    """One lineage rule as log10 coefficients on the parent's constants."""
    kind, of = rule.get("kind"), list(rule.get("of", []))
    out: dict[str, float] = {}
    if kind == "same" and len(of) == 1:
        out[of[0]] = 1.0
    elif kind == "ratio" and len(of) == 2:
        out[of[0]] = 1.0
        out[of[1]] = out.get(of[1], 0.0) - 1.0
    elif kind == "product":
        for name in of:
            out[name] = out.get(name, 0.0) + 1.0
        for name in rule.get("over", []):
            out[name] = out.get(name, 0.0) - 1.0
    else:
        return None
    return {n: c for n, c in out.items() if c != 0.0}


def _linear_lineage(combination: dict[str, float]) -> dict | None:
    """Back to the rule vocabulary `tcat-fit` reads; integer coefficients only."""
    if any(float(c) != int(c) for c in combination.values()):
        return None
    of = [n for n, c in combination.items() for _ in range(int(c)) if c > 0]
    over = [n for n, c in combination.items() for _ in range(int(-c)) if c < 0]
    if len(of) == 1 and not over:
        return {"kind": "same", "of": of}
    return {"kind": "product", "of": of, "over": over}


def compose_lineage(documents: list[dict]) -> dict[str, dict]:
    """The lineage of the LAST document relative to the FIRST one's parent.

    Each rewrite records its child's constants against its IMMEDIATE parent;
    a ladder of several rungs mints a child whose `derived_from` is the tool's
    input, and `tcat-fit` seeds it from a fit of THAT specification. Found
    2026-09-29: after vanish(O*) then vanish(*), the minted lineage called k_3
    the same as the parent's k_3, where it is k_3 / k4^2 of the input -- the
    anchored refit started eleven decades off and every start was
    inadmissible. The composition is exact: every rule is log-linear.
    """
    total: dict[str, dict[str, float]] | None = None
    for doc in documents:
        lineage = (doc.get("extensions") or {}).get("parameter_lineage") or {}
        step: dict[str, dict[str, float]] = {}
        for name, rule in lineage.items():
            linear = _lineage_linear(rule)
            if linear is not None:
                step[name] = linear
        if total is None:
            total = step
            continue
        composed = {}
        for name, combination in step.items():
            out: dict[str, float] = {}
            ok = True
            for inner, c in combination.items():
                if inner not in total:
                    ok = False
                    break
                for original, d in total[inner].items():
                    out[original] = out.get(original, 0.0) + c * d
            if ok:
                composed[name] = {n: v for n, v in out.items() if abs(v) > 1e-12}
        total = composed
    out = {}
    for name, combination in (total or {}).items():
        rule = _linear_lineage(combination)
        if rule is not None:
            out[name] = rule
    return out

def _require_plain_reversible(step: dict, number: int, move: str) -> None:
    if not step.get("reversible"):
        raise ValueError(
            f"{move}: step {number} ({step.get('name', step['equation'])!r}) is irreversible; "
            "the move needs a reverse constant to take to its limit")
    if step.get("constraint"):
        raise ValueError(
            f"{move}: step {number} ({step.get('name', step['equation'])!r}) already carries a "
            f"{step['constraint']['kind']} constraint; its reverse is not a free constant")


def _units_ratio(forward: str | None, reverse: str | None) -> str | None:
    """`log10(1/(mol_frac s))` over `log10(1/s)` -> `log10(1/mol_frac)`.

    Units are prose to the fitter but a reader checks them; a wrong unit on K
    is the kind of error that survives review because nothing computes on it.
    """
    if not forward or not reverse:
        return None
    m_f = re.match(r"^log10\((.*)\)$", forward.strip())
    m_r = re.match(r"^log10\((.*)\)$", reverse.strip())
    if not (m_f and m_r):
        return f"log10(({forward})/({reverse}))"
    names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", m_f.group(1) + " " + m_r.group(1))))
    symbols = {n: sp.Symbol(n, positive=True) for n in names}
    try:
        f = sp.sympify(re.sub(r"(?<=[A-Za-z_0-9)])\s+(?=[A-Za-z_(])", "*", m_f.group(1)), locals=symbols)
        r = sp.sympify(re.sub(r"(?<=[A-Za-z_0-9)])\s+(?=[A-Za-z_(])", "*", m_r.group(1)), locals=symbols)
    except (sp.SympifyError, SyntaxError, TypeError):
        return f"log10(({forward})/({reverse}))"
    return f"log10({sp.simplify(f / r)})"


def _render_side(gas: str | None, counts: dict[str, int], sites: int) -> str:
    tokens = []
    if gas:
        tokens.append(gas)
    for name, n in counts.items():
        tokens.append(f"{n} {name}" if n > 1 else name)
    if sites:
        tokens.append(f"{sites} *" if sites > 1 else "*")
    return " + ".join(tokens)


def _render_equation(gas_left, counts_left, sites_left, gas_right, counts_right, sites_right) -> str:
    """The examples' canonical form: gas first, adsorbates in declaration order,
    free sites last -- `CO* + O* -> CO2 + 2 *`."""
    return f"{_render_side(gas_left, counts_left, sites_left)} -> {_render_side(gas_right, counts_right, sites_right)}"


# ---------------------------------------------------------------- the moves

def require_independent_equilibria(mech, positions) -> None:
    """Refuse a set of equilibrated steps whose surface stoichiometry is dependent.

    Equilibrating every step of a closed cycle (CO adsorption, O2 adsorption and the
    surface reaction of an oxidation, all three) leaves one equilibrium relation the
    product of the others: one multiplier is undetermined and the DAE's Jacobian is
    singular, so the child cannot be integrated. The integrator refuses such a
    mechanism; refusing the REWRITE here makes it a recorded `rewrite-refused` with
    this reason, at proposal, instead of a refit failure found after a scoring pass.
    The test is the integrator's own: the adsorbate stoichiometry of the equilibrated
    steps must have full column rank."""
    positions = sorted(set(positions))
    S = np.zeros((len(mech.adsorbates), len(positions)))
    for col, position in enumerate(positions):
        step = mech.steps[position]
        for idx, stoich in step["reactants"].items():
            S[idx, col] -= stoich
        for idx, stoich in step["products"].items():
            S[idx, col] += stoich
    rank = int(np.linalg.matrix_rank(S)) if S.size else 0
    if rank < len(positions):
        raise ValueError(
            f"equilibrate: steps {[p + 1 for p in positions]} would all be quasi-equilibrated, "
            f"and their surface stoichiometry is dependent (rank {rank} of {len(positions)}): "
            "one equilibrium relation is the product of the others (a closed cycle at "
            "equilibrium carries no net rate), so the child is not integrable")


def equilibrate(document: dict, step_number: int) -> Rewrite:
    """k_i, k_-i -> inf at fixed K_i = k_i / k_-i: the step becomes a constraint."""
    parent = mech_mod.from_document(document)
    step = _step(document, step_number)
    i = step_number
    require_independent_equilibria(parent, list(parent.equilibrated_steps) + [i - 1])
    constraint = step.get("constraint") or {}
    closure = constraint.get("kind") == "thermodynamic_closure" and not constraint.get("equilibrated")
    if not closure:
        _require_plain_reversible(step, step_number, "equilibrate")
    child = copy.deepcopy(document)
    _strip_lineage(child)
    if closure:
        # The step's reverse was already DERIVED by closure; equilibrating it
        # removes the forward too, and K is what closure fixes. One parameter
        # fewer, no K added, the cycle constraint untouched.
        child["mechanism"]["steps"][i - 1]["constraint"]["equilibrated"] = True
        child["mechanism"]["steps"][i - 1]["constraint"]["notes"] = (
            (constraint.get("notes") or "") + f" Quasi-equilibrated: k{i} -> inf with K{i} "
            "fixed by closure; the step's net rate is the multiplier that keeps the relation "
            "satisfied.").strip()
        if is_joint(document):
            child["free_parameters"] = joint_free_parameters(
                document, lambda n: None if n == f"k{i}" else n)
        else:
            child["free_parameters"] = [copy.deepcopy(p) for p in document.get("free_parameters", [])
                                        if p["name"] != f"k{i}"]
        child["spec_id"] = f"{document['spec_id']}-qe{i}"
        child["name"] = f"{document.get('name', document['spec_id'])}; step {i} quasi-equilibrated"
        child_mech = mech_mod.from_document(child)
        renamed = {n: n for n in parent.constant_names if n != f"k{i}"}
        record_lineage(child, renamed, {})
        relations, eliminated, rate_law = symbolic_reduction(child)
        derivation = (f"quasi-equilibrium limit of step {i} ({step.get('name', step['equation'])}): "
                      f"k{i} -> inf with K{i} fixed by thermodynamic closure; "
                      f"{parent.n_constants} -> {child_mech.n_constants} free constants")
        return Rewrite(move="equilibrate", steps=(i,), document=child, derivation=derivation,
                       removed=(f"k{i}",), added=(), renamed=renamed,
                       relations=relations, eliminated=eliminated, rate_law=rate_law)
    child["mechanism"]["steps"][i - 1]["constraint"] = {
        "kind": "equilibrated",
        "notes": (f"quasi-equilibrium limit of the parent: k{i}, k_{i} -> inf at fixed "
                  f"K{i} = k{i}/k_{i}; the step's net rate is the multiplier that keeps "
                  "the relation satisfied"),
    }
    # A merged (Briggs-Haldane) or lumped step carries a `rate_law`: one
    # denominator over both directions, or a site exponent. Equilibrating it is
    # a VALID limit (PI, 2026-09-29: merging already gave up the elementary
    # steps, and the one denominator divides both directions, so K Pf = Pr
    # holds whatever Q is) -- and the rate law then describes nothing. Until
    # this fix the block stayed and the parser packed its Q as a free constant
    # that no row read: a dead parameter, counted against the F-gate and
    # fitted to noise (found on a joint ladder). The block goes, and its
    # constants with it: three parameters -> one K.
    rate_law = child["mechanism"]["steps"][i - 1].pop("rate_law", None) or {}
    dead_q = [t["constant"] for t in (rate_law.get("denominator") or {}).get("terms", [])
              if not t.get("derived")]
    declared = _declared(document)
    fwd, rev = declared.get(f"k{i}", {}), declared.get(f"k_{i}", {})
    # K's box is the PROJECTION of the parent's: no new prior enters with the
    # child, and every K the parent could have expressed is reachable.
    bounds = None
    if fwd.get("bounds") and rev.get("bounds"):
        bounds = [float(fwd["bounds"][0]) - float(rev["bounds"][1]),
                  float(fwd["bounds"][1]) - float(rev["bounds"][0])]
    entry = {"name": f"K{i}"}
    units = _units_ratio(fwd.get("units"), rev.get("units"))
    if units:
        entry["units"] = units
    if bounds:
        entry["bounds"] = bounds
    entry["description"] = f"equilibrium constant of step {i}, the limit of k{i}/k_{i}"
    params = []
    for p in document.get("free_parameters", []):
        if p["name"] == f"k{i}":
            params.append(entry)
        elif p["name"] == f"k_{i}" or p["name"] in dead_q:
            continue
        else:
            params.append(copy.deepcopy(p))
    if not any(p["name"] == f"K{i}" for p in params):
        params.append(entry)
    child["free_parameters"] = params
    if is_joint(document):
        # The Q's (dH_Q, dS_Q) pair goes with it: `joint_free_parameters` keeps
        # every entry it does not recognise, so the pair is dropped by name.
        child["free_parameters"] = [
            p for p in joint_free_parameters(
                document, lambda n: None if n in (f"k{i}", f"k_{i}") else n)
            if not any(p["name"] in (f"dH_{q}", f"dS_{q}") for q in dead_q)]
    child["spec_id"] = f"{document['spec_id']}-qe{i}"
    child["name"] = f"{document.get('name', document['spec_id'])}; step {i} quasi-equilibrated"
    child_mech = mech_mod.from_document(child)
    removed = (f"k{i}", f"k_{i}", *dead_q)
    renamed = {n: n for n in parent.constant_names if n not in removed}
    record_lineage(child, renamed, {f"K{i}": {"kind": "ratio", "of": [f"k{i}", f"k_{i}"]}})
    relations, eliminated, rate_law = symbolic_reduction(child)
    derivation = (f"quasi-equilibrium limit of step {i} ({step.get('name', step['equation'])}): "
                  f"k{i}, k_{i} -> inf at fixed K{i} = k{i}/k_{i}"
                  + (f"; the rate law's {dead_q} describe nothing once the step is a relation "
                     "and are removed" if dead_q else "")
                  + f"; {parent.n_constants} -> {child_mech.n_constants} free constants")
    return Rewrite(move="equilibrate", steps=(i,), document=child, derivation=derivation,
                   removed=removed, added=(f"K{i}",), renamed=renamed,
                   relations=relations, eliminated=eliminated, rate_law=rate_law)


def make_irreversible(document: dict, step_number: int) -> Rewrite:
    """k_-i -> 0: the step keeps its forward constant and loses its reverse."""
    parent = mech_mod.from_document(document)
    step = _step(document, step_number)
    _require_plain_reversible(step, step_number, "irreversible")
    i = step_number
    child = copy.deepcopy(document)
    _strip_lineage(child)
    child["mechanism"]["steps"][i - 1]["reversible"] = False
    child["free_parameters"] = [copy.deepcopy(p) for p in document.get("free_parameters", [])
                                if p["name"] != f"k_{i}"]
    child["spec_id"] = f"{document['spec_id']}-irr{i}"
    child["name"] = f"{document.get('name', document['spec_id'])}; step {i} irreversible"
    child_mech = mech_mod.from_document(child)
    renamed = {n: n for n in parent.constant_names if n != f"k_{i}"}
    record_lineage(child, renamed, {})
    derivation = (f"irreversibility limit of step {i} ({step.get('name', step['equation'])}): "
                  f"k_{i} -> 0; {parent.n_constants} -> {child_mech.n_constants} free constants")
    return Rewrite(move="irreversible", steps=(i,), document=child, derivation=derivation,
                   removed=(f"k_{i}",), added=(), renamed=renamed,
                   relations=symbolic_reduction(child)[0])


def mergeable_pairs(document: dict) -> list[tuple[int, int, str]]:
    """(producer, consumer, intermediate) triples the merge move can act on.

    X qualifies when exactly one step produces it and exactly one other,
    irreversible, step consumes it -- then k_consumer -> inf makes X quasi-steady
    at zero and the two steps one. A reversible consumer is excluded because its
    reverse would re-create X; an X that appears on both sides of one step is
    not an intermediate of that step. The merged equation must still carry at
    most one gas species per side, which is what the parser accepts.
    """
    mech = mech_mod.from_document(document)
    out = []
    for a, name in enumerate(mech.adsorbates):
        producers = [s for s in mech.steps if a in s["products"] and a not in s["reactants"]]
        consumers = [s for s in mech.steps if a in s["reactants"] and a not in s["products"]]
        if len(producers) != 1 or len(consumers) != 1:
            continue
        p, c = producers[0], consumers[0]
        if p is c or c["reversible"] or c["constraint"]:
            continue
        if p["equilibrium_index"] is not None:
            continue                      # an EQUILIBRATED producer is `lump`'s case, not merge's
        if p["products"][a] != 1 or c["reactants"][a] != 1:
            continue                      # a stoichiometry of 2 is a different limit
        if p["gas_reactant"] and c["gas_reactant"]:
            continue
        if p["gas_product"] and c["gas_product"]:
            continue
        out.append((p["step_number"], c["step_number"], name))
    return out


def merge_steps(document: dict, producer: int, consumer: int) -> Rewrite:
    """k_consumer -> inf with X quasi-steady at zero: two steps become one."""
    pairs = {(p, c): x for p, c, x in mergeable_pairs(document)}
    if (producer, consumer) not in pairs:
        raise ValueError(
            f"merge: steps {producer} and {consumer} do not share an intermediate that "
            f"only {producer} produces and only {consumer} (irreversibly) consumes; "
            f"mergeable pairs here: {sorted(pairs)}")
    x_name = pairs[(producer, consumer)]
    parent = mech_mod.from_document(document)
    p, c = parent.steps[producer - 1], parent.steps[consumer - 1]
    ads = list(parent.adsorbates)
    x = ads.index(x_name)

    def counts(side: dict[int, int], drop: int) -> dict[str, int]:
        return {ads[idx]: n for idx, n in sorted(side.items()) if idx != drop}

    left = counts(p["reactants"], x)
    for name, n in counts(c["reactants"], x).items():
        left[name] = left.get(name, 0) + n
    right = counts(p["products"], x)
    for name, n in counts(c["products"], x).items():
        right[name] = right.get(name, 0) + n
    # Keep the adsorbate declaration order on each side, as the examples do.
    order = {name: k for k, name in enumerate(ads)}
    left = dict(sorted(left.items(), key=lambda kv: order[kv[0]]))
    right = dict(sorted(right.items(), key=lambda kv: order[kv[0]]))
    equation = _render_equation(
        p["gas_reactant"] or c["gas_reactant"], left, p["sites_left"] + c["sites_left"],
        p["gas_product"] or c["gas_product"], right, p["sites_right"] + c["sites_right"])

    child = copy.deepcopy(document)
    _strip_lineage(child)
    raw_p = child["mechanism"]["steps"][producer - 1]
    raw_c = child["mechanism"]["steps"][consumer - 1]
    merged = {
        "equation": equation,
        "name": f"{raw_p.get('name', f'step {producer}')} + {raw_c.get('name', f'step {consumer}')}, "
                f"{x_name} quasi-steady",
        "reversible": False,
    }
    if "forward" in (raw_p.get("modified") or ()):
        merged["modified"] = ["forward"]           # the merged step keeps the producer's constant
    steps = child["mechanism"]["steps"]
    steps[producer - 1] = merged
    del steps[consumer - 1]
    child["mechanism"]["adsorbates"] = [a for a in child["mechanism"]["adsorbates"]
                                        if a["name"] != x_name]

    # Constants: the consumer's go, the producer's reverse goes (X is never
    # there to run it), and every step after the consumer renumbers.
    def child_name(name: str) -> str | None:
        step, kind = constant_step(name)
        if step == consumer:
            return None
        if step == producer and kind == "reverse":
            return None
        if step > consumer:
            step -= 1
        return _keep_prime(name, {"forward": f"k{step}", "reverse": f"k_{step}",
                                  "equilibrium": f"K{step}"}[kind])

    renamed = {}
    removed = []
    for name in parent.constant_names:
        new = child_name(name)
        if new is None:
            removed.append(name)
        else:
            renamed[name] = new
    params = []
    for entry in document.get("free_parameters", []):
        new = child_name(entry["name"])
        if new is None:
            continue
        entry = copy.deepcopy(entry)
        entry["name"] = new
        params.append(entry)
    child["free_parameters"] = params
    if is_joint(document):
        child["free_parameters"] = joint_free_parameters(document, child_name,
                                                         dropped_adsorbates=(x_name,))
    child["spec_id"] = f"{document['spec_id']}-merge{producer}{consumer}"
    child["name"] = (f"{document.get('name', document['spec_id'])}; steps {producer} and "
                     f"{consumer} merged, {x_name} removed")
    child_mech = mech_mod.from_document(child)
    assert child_mech.constant_names == tuple(renamed[n] for n in parent.constant_names
                                              if n in renamed), (
        "merge renumbering disagrees with the parser's packing order")
    record_lineage(child, renamed, {})
    derivation = (f"quasi-steady-state limit of {x_name}: k{consumer} -> inf, steps {producer} "
                  f"({p['name']}) and {consumer} ({c['name']}) merged into '{equation}', "
                  f"{x_name} removed; {parent.n_constants} -> {child_mech.n_constants} free constants")
    return Rewrite(move="merge", steps=(producer, consumer), document=child,
                   derivation=derivation, removed=tuple(removed), added=(), renamed=renamed,
                   relations=symbolic_reduction(child)[0])


def lumpable_pairs(document: dict) -> list[tuple[int, int, str]]:
    """(equilibrated producer, irreversible consumer, intermediate) triples for `lump`.

    The same shape as `mergeable_pairs`, with the producer QUASI-EQUILIBRATED: its
    K and the consumer's k then appear only as a product in the observable (the
    intermediate's coverage is K times the producer's reactant activities over
    the sites it releases), which is the cross-step ridge a fit reports as
    opposite-sign loadings on K_i and k_j.
    """
    mech = mech_mod.from_document(document)
    out = []
    for a, name in enumerate(mech.adsorbates):
        producers = [s for s in mech.steps if a in s["products"] and a not in s["reactants"]]
        consumers = [s for s in mech.steps if a in s["reactants"] and a not in s["products"]]
        if len(producers) != 1 or len(consumers) != 1:
            continue
        p, c = producers[0], consumers[0]
        if p is c or p["equilibrium_index"] is None or c["reversible"] or c["constraint"]:
            continue
        if p["products"][a] != 1 or c["reactants"][a] != 1:
            continue
        if p["gas_reactant"] and c["gas_reactant"]:
            continue
        if p["gas_product"] and c["gas_product"]:
            continue
        out.append((p["step_number"], c["step_number"], name))
    return out


def lump_steps(document: dict, producer: int, consumer: int) -> Rewrite:
    """K_producer -> 0, k_consumer -> inf at fixed product: the intermediate is gone.

    With the producer at equilibrium, theta_X = K Pf_p / (rest of Pr_p), so the
    consumer's rate is k K Pf_p (rest of Pr_c) / (rest of Pr_p). The merged step
    has the producer's reactants and the consumer's other reactants on the left,
    the producer's other products and the consumer's products on the right, and
    a forward rate whose vacancy exponent is sites_left(p) - sites_right(p) +
    sites_left(c): NEGATIVE when the equilibrium releases a site before the slow
    step, which is why the child needs `rate_law.site_exponent` and why the
    grammar alone could not carry it.
    """
    pairs = {(p, c): x for p, c, x in lumpable_pairs(document)}
    if (producer, consumer) not in pairs:
        raise ValueError(
            f"lump: steps {producer} and {consumer} do not share an intermediate that only "
            f"an EQUILIBRATED {producer} produces and only an irreversible {consumer} consumes; "
            f"lumpable pairs here: {sorted(pairs)}")
    x_name = pairs[(producer, consumer)]
    parent = mech_mod.from_document(document)
    p, c = parent.steps[producer - 1], parent.steps[consumer - 1]
    ads = list(parent.adsorbates)
    x = ads.index(x_name)
    other_products_p = {idx: n for idx, n in p["products"].items() if idx != x}
    if other_products_p:
        raise ValueError(
            f"lump: the equilibrated step {producer} produces {[ads[i] for i in other_products_p]} "
            f"beside {x_name}; solving its relation for {x_name} would put those coverages in a "
            "denominator, which the rate-law grammar does not carry")

    def counts(side, drop):
        return {ads[idx]: n for idx, n in sorted(side.items()) if idx != drop}

    left = counts(p["reactants"], x)
    for name, n in counts(c["reactants"], x).items():
        left[name] = left.get(name, 0) + n
    right = counts(c["products"], x)
    order = {name: k for k, name in enumerate(ads)}
    left = dict(sorted(left.items(), key=lambda kv: order[kv[0]]))
    right = dict(sorted(right.items(), key=lambda kv: order[kv[0]]))
    sites_left = p["sites_left"] + c["sites_left"]
    sites_right = p["sites_right"] + c["sites_right"]
    exponent = p["rate_sites"] - p["sites_right"] + c["rate_sites"]
    equation = _render_equation(p["gas_reactant"] or c["gas_reactant"], left, sites_left,
                                p["gas_product"] or c["gas_product"], right, sites_right)

    child = copy.deepcopy(document)
    _strip_lineage(child)
    raw_p = child["mechanism"]["steps"][producer - 1]
    raw_c = child["mechanism"]["steps"][consumer - 1]
    merged = {
        "equation": equation,
        "name": f"{raw_p.get('name', f'step {producer}')} + {raw_c.get('name', f'step {consumer}')}, "
                f"{x_name} lumped through the equilibrium",
        "reversible": False,
    }
    merged["modified"] = ["forward"]               # its constant is K_p k_c: modified
    if exponent != sites_left:
        merged["rate_law"] = {
            "site_exponent": exponent,
            "notes": (f"K{producer} k{consumer} theta-product over theta_*^{-exponent + sites_left}: "
                      f"the equilibrium of step {producer} releases a site before the slow step"),
        }
    steps = child["mechanism"]["steps"]
    steps[producer - 1] = merged
    del steps[consumer - 1]
    child["mechanism"]["adsorbates"] = [a for a in child["mechanism"]["adsorbates"]
                                        if a["name"] != x_name]

    lumped = f"k{producer}{PRIME}"

    def child_name(name):
        step, kind = constant_step(name)
        if step == consumer:
            return None
        if step == producer:
            return lumped if kind == "equilibrium" else None
        if step > consumer:
            step -= 1
        return _keep_prime(name, {"forward": f"k{step}", "reverse": f"k_{step}",
                                  "equilibrium": f"K{step}"}[kind])

    renamed, removed = {}, []
    for name in parent.constant_names:
        new = child_name(name)
        if name == f"K{producer}" or new is None:
            removed.append(name)
        else:
            renamed[name] = new
    removed.append(f"k{consumer}") if f"k{consumer}" not in removed else None
    declared = _declared(document)
    Kp, kc = declared.get(f"K{producer}", {}), declared.get(f"k{consumer}", {})
    entry = {"name": lumped,
             "description": f"lumped constant: the limit of K{producer} k{consumer}"}
    if Kp.get("bounds") and kc.get("bounds"):
        entry["bounds"] = [float(Kp["bounds"][0]) + float(kc["bounds"][0]),
                           float(Kp["bounds"][1]) + float(kc["bounds"][1])]
    units = None
    if Kp.get("units") and kc.get("units"):
        units = _units_product(Kp["units"], kc["units"])
    if units:
        entry["units"] = units
    params = []
    for e in document.get("free_parameters", []):
        step, kind = constant_step(e["name"]) if constant_step(e["name"]) else (None, None)
        if step == producer and kind == "equilibrium":
            params.append(entry)
            continue
        new = child_name(e["name"]) if step is not None else e["name"]
        if new is None:
            continue
        e = copy.deepcopy(e); e["name"] = new
        params.append(e)
    child["free_parameters"] = params
    child["spec_id"] = f"{document['spec_id']}-lump{producer}{consumer}"
    child["name"] = (f"{document.get('name', document['spec_id'])}; steps {producer} and "
                     f"{consumer} lumped through {x_name}")
    child_mech = mech_mod.from_document(child)
    assert child_mech.constant_names == tuple(p_["name"] for p_ in params), (
        child_mech.constant_names, [p_["name"] for p_ in params])
    if is_joint(document):
        raise ValueError("lump: a joint (thermodynamic) specification has no equilibrated step "
                         "with a free K to lump through; use qss, whose Q -> inf corner is this limit")
    record_lineage(child, renamed, {lumped: {"kind": "product",
                                             "of": [f"K{producer}", f"k{consumer}"]}})
    derivation = (f"fixed-product limit of the equilibrated step {producer} ({p['name']}) and step "
                  f"{consumer} ({c['name']}): K{producer} -> 0, k{consumer} -> inf at fixed "
                  f"K{producer} k{consumer}; {x_name} removed, one step '{equation}' with rate ~ "
                  f"theta_*^{exponent}; {parent.n_constants} -> {child_mech.n_constants} free constants")
    return Rewrite(move="lump", steps=(producer, consumer), document=child, derivation=derivation,
                   removed=tuple(removed), added=(lumped,), renamed=renamed,
                   relations=symbolic_reduction(child)[0])


def _units_product(a: str, b: str) -> str | None:
    m_a = re.match(r"^log10\((.*)\)$", a.strip())
    m_b = re.match(r"^log10\((.*)\)$", b.strip())
    if not (m_a and m_b):
        return None
    names = sorted(set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", m_a.group(1) + " " + m_b.group(1))))
    symbols = {n: sp.Symbol(n, positive=True) for n in names}
    try:
        fa = sp.sympify(re.sub(r"(?<=[A-Za-z_0-9)])\s+(?=[A-Za-z_(])", "*", m_a.group(1)), locals=symbols)
        fb = sp.sympify(re.sub(r"(?<=[A-Za-z_0-9)])\s+(?=[A-Za-z_(])", "*", m_b.group(1)), locals=symbols)
    except (sp.SympifyError, SyntaxError, TypeError):
        return None
    return f"log10({sp.simplify(fa * fb)})"


def apply(document: dict, move: str, steps: tuple, *, parent_values: dict | None = None) -> Rewrite:
    """Dispatch by move name; what `propose.py` hands to the tool.

    `vanish` takes a SPECIES, ``steps = (name,)``; every other move takes step
    numbers. On a document that already declares a quasi-steady species only
    `vanish` applies: the step moves renumber steps, and the quasi-steady
    references are step numbers (a named follow-up, not needed for CO
    oxidation, where the vanishing species are the last limits the data asks
    for)."""
    if move == "vanish":
        (species,) = steps
        return vanish(document, species, parent_values=parent_values)
    if document.get("mechanism", {}).get("quasi_steady"):
        raise ValueError(
            f"{move}: {document.get('spec_id')} declares quasi-steady species "
            f"{[q['species'] for q in document['mechanism']['quasi_steady']]}; the step moves "
            "renumber steps its references name. Take step limits before species limits.")
    if move == "equilibrate":
        (i,) = steps
        return equilibrate(document, i)
    if move == "merge":
        p, c = steps
        return merge_steps(document, p, c)
    if move == "lump":
        p, c = steps
        return lump_steps(document, p, c)
    if move == "qss":
        from . import qss as _qss

        p, c = steps
        species = next(x for x, pp, cc in _qss.qss_candidates(document) if (pp, cc) == (p, c))
        return _qss.qss_lump(document, species)
    raise ValueError(f"unknown move {move!r}; moves are {MOVES}")


# ------------------------------------------------------------ species limits

def _term_constant(mech, step: dict, direction: str) -> str | None:
    """The parent's constant NAME on one rate term, or None for a unit term."""
    slot = step["forward_index"] if direction == "forward" else step["reverse_index"]
    # a closure-DERIVED slot sits after the free constants: it has no free name,
    # and a limit scales it through closure rather than by renaming
    return None if slot is None or slot >= len(mech.constant_names) else mech.constant_names[slot]


def _terms(mech):
    """Every rate term of a mass-action mechanism: (step, direction)."""
    for step in mech.steps:
        yield step, "forward"
        if step["reversible"]:
            yield step, "reverse"


def vanishable_species(document: dict) -> list[tuple[str, tuple[int, str]]]:
    """(species, reference term) pairs the `vanish` move can act on.

    A species qualifies when it is not already quasi-steady, every step is
    plain mass action -- a thermodynamic-closure constraint allowed, an equilibrated
    step or a rational rate law not (the limit is defined there), some
    term carries it to the first power without carrying another quasi-steady
    species (that term is the reference: the first such in step order,
    forward before reverse), and -- for an adsorbate -- some term produces it
    (a species nothing produces is zero already; there is no limit to take).
    The vacancy `*` is a candidate like any adsorbate: its limit is the
    saturated surface.
    """
    mech = mech_mod.from_document(document)
    # Thermodynamic closure is compatible with a species limit: every term
    # carrying X^p scales by lambda^p, so each step's K scales by lambda to X's net
    # stoichiometry in that step, and X cancels around the catalytic cycle -- the
    # product closure fixes is unchanged, and the derived reverse follows in the
    # child's units (tcat_kinetics.thermo.closure_map). An EQUILIBRATED step or a
    # rational rate law is still refused.
    def _plain(s):
        c = s["constraint"]
        return (c is None or (c["kind"] == "thermodynamic_closure" and not c.get("equilibrated"))) \
            and s["denominator"] is None and s["rate_sites"] == s["sites_left"]
    if not all(_plain(s) for s in mech.steps):
        return []
    already = set(mech.quasi_steady_species)
    others = [q["index"] for q in mech.quasi_steady]
    out = []
    for name in ("*",) + tuple(mech.adsorbates):
        if name in already:
            continue
        index = None if name == "*" else mech.adsorbates.index(name)
        # The reference is the term carrying the FEWEST other species (the
        # vacancy counted), step order and forward first on a tie. The unit
        # term can never be scaled again, so a reference that also carries the
        # vacancy closes the saturated-surface limit for good: measured on the
        # joint CO-oxidation ladder, where CO2*'s first-in-order term was
        # `CO2* + * -> CO* + O*` and vanish(*) then had no candidate.
        options = []
        for order, (step, direction) in enumerate(_terms(mech)):
            if _term_constant(mech, step, direction) is None:
                continue
            if mech_mod.species_power(step, direction, index) != 1:
                continue
            if any(mech_mod.species_power(step, direction, o) for o in others):
                continue
            side = step["reactants"] if direction == "forward" else step["products"]
            sites = step["rate_sites"] if direction == "forward" else step["sites_right"]
            crowd = len([a for a in side if a != index]) + (1 if sites and index is not None else 0)
            options.append((crowd, order, (step["step_number"], direction)))
        if not options:
            continue
        reference = min(options)[2]
        if index is not None:
            produced = any(
                (step["products"].get(index, 0) if d == "forward" else step["reactants"].get(index, 0))
                for step, d in _terms(mech))
            if not produced:
                continue
        # a term carrying BOTH this species and an existing one must not be an
        # existing reference (its unit constant could not absorb two scales)
        if any(mech_mod.species_power(step, d, index)
               and (step["forward_index"] if d == "forward" else step["reverse_index"]) is None
               for step, d in _terms(mech)):
            continue
        out.append((name, reference))
    return out


def _structure(document: dict):
    """The document's mechanism with every quasi-steady declaration removed:
    the elementary step structure the thermochemistry is written on."""
    return mech_mod.from_document(mech_mod.strip_quasi_steady(document))


def _joint_model(document: dict):
    """The joint model of a document, built without data: names and linear maps only."""
    from tcat_kinetics.thermo_model import build_from_spec

    return build_from_spec(mech_mod.from_document(document), ())


def joint_limit_directions(document: dict, species: str) -> tuple[dict, dict]:
    """The (enthalpy, entropy) directions of a joint `vanish(species)`, in the
    PARENT document's own parameter names.

    On the energy landscape (`thermo_model.landscape_frame`) an adsorbate's limit
    is its own coordinate pair and the free site's is every surface state moving
    down by its number of sites; the direction is written there and carried into
    whatever coordinates the parent uses -- barrier coordinates for an unreduced
    parent, landscape coordinates (decomposed along the parent's own removed
    directions) for a parent that already has a vanished species. What the data
    must be blind to for the limit to be free."""
    from tcat_kinetics.thermo_model import landscape_frame

    model = _joint_model(document)
    inner = model.inner if model.inner is not None else model
    ads = list(inner.mech.adsorbates)
    entry = {"species": species}
    if species == "*":
        taken = {e["species"] for e in document["mechanism"].get("quasi_steady", [])}
        entry["reference_adsorbate"] = next(a for a in ads if a not in taken)
    new = landscape_frame(inner, [entry])["removed"]
    full = landscape_frame(inner, [])
    out = []
    for col in range(new.shape[1]):
        d_psi = new[:, col]
        if model.inner is None:
            d = np.linalg.solve(full["psi_matrix"], d_psi)
        else:
            basis = np.hstack([model.psi_select, model.removed])
            d = np.linalg.solve(basis, d_psi)[:model.psi_select.shape[1]]
        out.append({n: float(v) for n, v in zip(model.names, d) if abs(v) > 1e-12})
    return out[0], out[1]


def vanish_direction(document: dict, species: str) -> dict[str, float]:
    """The limit's direction: per-temperature, +p on every term's log10
    constant carrying the species to the power p, the reference included; on a
    joint document, the ENTHALPY direction of G_species -> +inf (taking dH to
    infinity at any fixed dS is the limit at every temperature). What the data
    must be blind to for the limit to be free."""
    if is_joint(document):
        return joint_limit_directions(document, species)[0]
    mech = mech_mod.from_document(document)
    index = None if species == "*" else mech.adsorbates.index(species)
    out = {}
    for step, direction in _terms(mech):
        p = mech_mod.species_power(step, direction, index)
        name = _term_constant(mech, step, direction)
        if p and name is not None:
            out[name] = float(p)
    return out


def _landscape_description(name: str) -> str:
    if name.startswith("H_TS"):
        return (f"enthalpy of step {name[4:]}'s transition state, measured from its reactants' gas "
                "parents and free sites (kJ/mol)")
    if name.startswith("logA_TS"):
        return (f"log10 prefactor of step {name[7:]} measured from its reactants' gas parents: "
                "log10 A + sum(nu dS_a) / (R ln 10)")
    if name.startswith("S_TS"):
        return f"entropy of step {name[4:]}'s transition state from its reactants' gas parents (J/mol/K)"
    if "-" in name:
        kind, rest = name.split("_", 1)
        a, ref = rest.split("-", 1)
        return f"{'enthalpy' if kind == 'dH' else 'entropy'} of {a} relative to {ref} (competitive adsorption)"
    return f"{name} (from its gas parent and a bare site)"


def vanish(document: dict, species: str, *, parent_values: dict | None = None) -> Rewrite:
    """theta_X -> 0 with every term carrying it fast: X becomes quasi-steady.

    Every rate term carrying theta_X^p has its constant scaled by lambda^p and
    theta_X ~ 1/lambda; the scaled coverage w_X = lambda theta_X is finite and
    becomes an algebraic unknown of the integrator (`mechanism.quasi_steady`).
    The overall scale of those constants is what the data cannot see -- the
    flat direction `vanish_direction` names -- so ONE term, the reference,
    loses its constant (the parameter the move removes) and every other scaled
    term keeps its NAME with the value k / k_ref^p. For the vacancy that is the
    saturated-surface limit (every site-consuming constant of a CO-oxidation
    fit, 2026-09-29); for an adsorbate it is the quasi-steady state of an
    intermediate with any number of producers and consumers, including a
    quadratic one (O* from `O2* + * <=> 2 O*` and `CO* + O* -> CO2 + 2 *`),
    which `merge` and `qss` (one producer, one consumer) cannot write.
    """
    candidates = dict(vanishable_species(document))
    if species not in candidates:
        raise ValueError(
            f"vanish: {species!r} cannot be taken to zero on {document.get('spec_id')}; "
            f"candidates here: {sorted(candidates)}")
    reference = candidates[species]
    parent = mech_mod.from_document(document)
    index = None if species == "*" else parent.adsorbates.index(species)
    ref_step = parent.steps[reference[0] - 1]
    ref_name = _term_constant(parent, ref_step, reference[1])

    child = copy.deepcopy(document)
    _strip_lineage(child)
    entry = {"species": species, "reference": {"step": reference[0], "direction": reference[1]},
             "notes": f"{ref_name} is the unit: w_{species} = {ref_name} theta_{species} of the parent"}
    removed_joint = ()
    if is_joint(document):
        # The child is written on the energy landscape: transition states and the
        # adsorbates that remain. A vanished adsorbate simply has no coordinate;
        # the saturated surface reads every surface energy against the most
        # abundant surface intermediate, whose own pair is the coordinate the
        # limit removes (`thermo_model._build_quasi_steady`).
        if species == "*":
            taken = {e["species"] for e in document["mechanism"].get("quasi_steady", [])}
            remaining = [a for a in parent.adsorbates if a not in taken]
            if parent_values is None:
                raise ValueError(
                    "vanish('*') on a joint specification reads surface energies against the most "
                    "abundant surface intermediate, chosen from the parent's fit; pass parent_values")
            # most strongly bound = most abundant on a saturated surface; the choice
            # only sets which relative energies are displayed, never the model
            reference_ads = min(remaining, key=lambda a: parent_values.get(f"dH_{a}", 0.0))
            entry["reference_adsorbate"] = reference_ads
            entry["notes"] += (f"; surface energies relative to {reference_ads}, the most strongly "
                               "bound adsorbate at the parent (every transition state once per site)")
            removed_joint = (f"dH_{reference_ads}", f"dS_{reference_ads}")
        else:
            removed_joint = (f"dH_{species}", f"dS_{species}")
    child["mechanism"].setdefault("quasi_steady", []).append(entry)
    scaled = {}
    for step, direction in _terms(parent):
        p = mech_mod.species_power(step, direction, index)
        name = _term_constant(parent, step, direction)
        if p and name is not None and name != ref_name:
            scaled[name] = p
    for step, direction in _terms(parent):
        name = _term_constant(parent, step, direction)
        if name in scaled:
            raw = child["mechanism"]["steps"][step["step_number"] - 1]
            marks = list(raw.get("modified") or [])
            if direction not in marks:
                marks.append(direction)
            raw["modified"] = sorted(marks)
    declared = _declared(document)
    ref_bounds = (declared.get(ref_name) or {}).get("bounds")
    params = []
    for entry in document.get("free_parameters", []):
        if is_joint(document):
            continue                                  # rewritten on the landscape below
        if entry["name"] == ref_name:
            continue
        entry = copy.deepcopy(entry)
        p = scaled.get(entry["name"])
        if p:
            # The image of the parent's box under k / k_ref^p: the child's box
            # contains every point the parent could embed.
            if ref_bounds and entry.get("bounds"):
                lo, hi = entry["bounds"]
                entry["bounds"] = [float(lo - p * ref_bounds[1]), float(hi - p * ref_bounds[0])]
            entry["description"] = (f"{entry['name']} / {ref_name}^{p} of the parent "
                                    f"({species} quasi-steady; scaled units)")
            entry["name"] = entry["name"] if entry["name"].endswith(PRIME) else entry["name"] + PRIME
        params.append(entry)
    child["free_parameters"] = params
    if is_joint(document):
        carried = inner_bounds(document)
        names_j, boxes = landscape_boxes(child, carried)
        child["free_parameters"] = [
            {"name": n, "bounds": list(boxes[n]), "description": _landscape_description(n)}
            for n in names_j if n != "log10_scale"]
        if carried:
            child.setdefault("extensions", {})[INNER_BOUNDS_KEY] = carried
    tag = "vacancy" if species == "*" else _safe(species).lower().strip("_")
    child["spec_id"] = f"{document['spec_id']}-vanish-{tag}"
    child["name"] = (f"{document.get('name', document['spec_id'])}; "
                     + ("saturated surface (theta_* -> 0)" if species == "*"
                        else f"{species} quasi-steady (theta -> 0)"))
    child_mech = mech_mod.from_document(child)
    renamed = {n: n for n in parent.constant_names if n != ref_name and n not in scaled}
    primed = {n: n if n.endswith(PRIME) else n + PRIME for n in scaled}
    linear = {primed[n]: {n: 1.0, ref_name: -float(p)} for n, p in scaled.items()}
    lineage = {primed[n]: {"kind": "product", "of": [n], "over": [ref_name] * p}
               for n, p in scaled.items()}
    record_lineage(child, renamed, lineage)
    assert set(child_mech.constant_names) == set(renamed) | set(primed.values()), (
        "vanish bookkeeping disagrees with the parser's packing", child_mech.constant_names)
    derivation = (
        f"quasi-steady limit of {'the vacancy (saturated surface)' if species == '*' else species}: "
        f"every term carrying theta_{species}^p scaled by lambda^p, theta_{species} ~ 1/lambda; "
        f"{ref_name} is the unit of w_{species}, "
        + (", ".join(f"{primed[n]} = {n}/{ref_name}" + (f"^{p}" if p != 1 else "") for n, p in scaled.items())
           or "no other term scaled")
        + f"; {parent.n_constants} -> {child_mech.n_constants} free constants")
    if removed_joint:
        derivation += (f"; joint: on the energy landscape, {removed_joint[0]} and {removed_joint[1]} "
                       "are the coordinates the limit removes")
    return Rewrite(move="vanish", steps=(species,), document=child, derivation=derivation,
                   removed=tuple(removed_joint) if removed_joint else (ref_name,), added=(), renamed=renamed,
                   linear=linear, eliminated=_vanish_closed_form(child, species))


#: The closed form is written only for a balance of at most this order in the
#: new w (the rate-law-numerics rule: never above quadratic).
CLOSED_FORM_MAX_ORDER = 2


def _vanish_closed_form(document: dict, species: str) -> dict[str, str]:
    """sympy's closed form of the NEWLY vanished species' scaled coverage, for
    the REPORT only, with every earlier w kept as a symbol.

    The integrator solves the algebraic rows by Newton on ln w; this is what a
    reader expects to see beside them (for the vacancy, linear: w_* = N / D).
    One equation in one unknown, and only up to quadratic order: solving every
    w jointly as a polynomial system ran for more than an hour on the third
    CO-oxidation limit (2026-09-29), for a string nobody computes with. Empty
    where the balance is above that order or has no single positive root."""
    try:
        mech = mech_mod.from_document(document)
        idx = {q["index"]: q["species"] for q in mech.quasi_steady}
        theta = {a: sp.Symbol(f"theta_{_safe(n)}", positive=True)
                 for a, n in enumerate(mech.adsorbates) if a not in idx}
        w = {q["species"]: sp.Symbol(f"w_{_safe(q['species'])}", positive=True)
             for q in mech.quasi_steady}
        y = {g: sp.Symbol(f"y_{_safe(g)}", positive=True) for g in mech.gas}
        k = {n: sp.Symbol(n, positive=True) for n in mech.constant_names}

        def term(step, direction):
            name = _term_constant(mech, step, direction)
            v = sp.Integer(1) if name is None else k[name]
            spec = step["reactants"] if direction == "forward" else step["products"]
            for a, n in spec.items():
                v = v * (w[idx[a]] ** n if a in idx else theta[a] ** n)
            sites = step["rate_sites"] if direction == "forward" else step["sites_right"]
            if sites:
                v = v * (w["*"] ** sites if "*" in w else (1 - sum(theta.values())) ** sites)
            gas = step["gas_reactant"] if direction == "forward" else step["gas_product"]
            return v * (y[gas] if gas else 1)

        rates = [term(s, "forward") - (term(s, "reverse") if s["reversible"] else 0)
                 for s in mech.steps]
        q = next(q for q in mech.quasi_steady if q["species"] == species)
        if q["index"] is None:
            net = sum(r * (s["sites_right"] - s["sites_left"]) for r, s in zip(rates, mech.steps))
        else:
            a = q["index"]
            net = sum(r * (s["products"].get(a, 0) - s["reactants"].get(a, 0))
                      for r, s in zip(rates, mech.steps))
        unknown = w[species]
        row = sp.expand(net)
        if sp.Poly(row, unknown).degree() > CLOSED_FORM_MAX_ORDER:
            return {}
        solutions = sp.solve(row, unknown)
        if len(solutions) != 1:
            return {}
        return {str(unknown): str(sp.simplify(solutions[0]))}
    except Exception:                                     # noqa: BLE001 -- prose only
        return {}


# ---------------------------------------------------------------- sympy

def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]", "_", name.replace("*", "_s"))


def _physical_branch(solutions, theta, y, K):
    """The solution whose eliminated coverages are positive on the interior.

    A quadratic relation (`O2* + * <=> 2 O*`) has two roots and `positive=True`
    on the symbols does not make sympy drop the negative one. Evaluate each
    solution at a few interior points -- small positive coverages summing below
    one, positive activities and constants -- and keep the one that is positive
    at all of them. The DAE integrator's projected phase makes the same choice
    numerically; the test that compares the two is what holds them together.

    A point at which NO solution is admissible says nothing about which branch is
    physical and is skipped: random constants can make a quasi-steady balance
    infeasible there (tcat-reduce#8: the QSS of CO2* after equilibrating step 2
    has a negative discriminant at one point, so both roots are complex and the
    old all-points rule refused the real branch too). Admissible means real and
    in (0, 1], a coverage; without the upper bound the far root of that
    quadratic (50.9 at one point) passes as "positive". None when no branch, or
    more than one, survives every informative point.
    """
    import random

    rng = random.Random(0)
    points = []
    for _ in range(8):
        cov = {sym: rng.uniform(0.01, 0.2) for sym in theta.values()}
        cov.update({sym: rng.uniform(0.05, 0.9) for sym in y.values()})
        cov.update({sym: 10 ** rng.uniform(-2, 2) for sym in K.values()})
        points.append(cov)

    def admissible(solution, point):
        for expr in solution.values():
            value = expr.subs(point)
            try:
                if not (value.is_real and 0 < float(value) <= 1):
                    return False
            except TypeError:
                return False
        return True

    table = [[admissible(s, p) for p in points] for s in solutions]
    informative = [j for j in range(len(points)) if any(row[j] for row in table)]
    if not informative:
        return None
    survivors = [s for s, row in zip(solutions, table) if all(row[j] for j in informative)]
    return survivors[0] if len(survivors) == 1 else None


def symbolic_reduction(document: dict) -> tuple[tuple[str, ...], dict[str, str], dict[str, str]]:
    """The closed form of a mechanism's equilibrated steps, when sympy can find it.

    Returns ``(relations, eliminated, rate_law)``: each equilibrated step's
    relation ``K_i * Pf_i - Pr_i`` in coverages and gas activities; the
    coverages those relations plus the site balance eliminate, as expressions
    in the remaining coverages; and every kinetic step's rate with those
    substitutions made -- the Langmuir-Hinshelwood form. Empty dicts when the
    system has no closed form (then the DAE is the only statement of the
    model, and the report says so by their absence).

    Which coverage a relation eliminates: the adsorbate on the step's product
    side with the largest stoichiometry that no other equilibrated step has
    already claimed, else one on the reactant side. Symbols are declared
    positive so sympy returns the physical root of a quadratic relation.
    """
    mech = mech_mod.from_document(document)
    if not mech.equilibrated_steps:
        return (), {}, {}
    theta = {name: sp.Symbol(f"theta_{_safe(name)}", positive=True) for name in mech.adsorbates}
    y = {name: sp.Symbol(f"y_{_safe(name)}", positive=True) for name in mech.gas}
    theta_v = 1 - sum(theta.values())
    K = {}
    relations = []
    targets = []
    claimed: set[str] = set()
    for pos in mech.equilibrated_steps:
        step = mech.steps[pos]
        i = step["step_number"]
        K[i] = sp.Symbol(f"K{i}", positive=True)
        pf = theta_v ** step["sites_left"]
        for idx, n in step["reactants"].items():
            pf *= theta[mech.adsorbates[idx]] ** n
        if step["gas_reactant"]:
            pf *= y[step["gas_reactant"]]
        pr = theta_v ** step["sites_right"]
        for idx, n in step["products"].items():
            pr *= theta[mech.adsorbates[idx]] ** n
        if step["gas_product"]:
            pr *= y[step["gas_product"]]
        relations.append(sp.expand(K[i] * pf - pr))
        candidates = sorted(step["products"].items(), key=lambda kv: -kv[1]) \
            + sorted(step["reactants"].items(), key=lambda kv: -kv[1])
        target = next((mech.adsorbates[idx] for idx, _ in candidates
                       if mech.adsorbates[idx] not in claimed), None)
        if target is not None:
            claimed.add(target)
            targets.append(theta[target])
    rendered = tuple(f"{sp.sstr(r)} = 0" for r in relations)
    if len(targets) != len(relations):
        return rendered, {}, {}
    try:
        solutions = sp.solve(relations, targets, dict=True)
    except (NotImplementedError, ValueError):
        return rendered, {}, {}
    if not solutions:
        return rendered, {}, {}
    solution = _physical_branch(solutions, theta, y, K)
    if solution is None:
        return rendered, {}, {}
    eliminated = {str(sym): sp.sstr(sp.simplify(expr)) for sym, expr in solution.items()}
    rate_law = {}
    for pos, step in enumerate(mech.steps):
        if pos in mech.equilibrated_steps:
            continue
        i = step["step_number"]
        kf = sp.Symbol(f"k{i}", positive=True)
        fwd = kf * theta_v ** step["rate_sites"]
        for idx, n in step["reactants"].items():
            fwd *= theta[mech.adsorbates[idx]] ** n
        if step["gas_reactant"]:
            fwd *= y[step["gas_reactant"]]
        rate = fwd
        if step["reverse_index"] is not None:
            kr = sp.Symbol(f"k_{i}", positive=True)
            rev = kr * theta_v ** step["sites_right"]
            for idx, n in step["products"].items():
                rev *= theta[mech.adsorbates[idx]] ** n
            if step["gas_product"]:
                rev *= y[step["gas_product"]]
            rate = fwd - rev
        rate_law[step["name"]] = sp.sstr(sp.simplify(rate.subs(solution)))
    return rendered, eliminated, rate_law
