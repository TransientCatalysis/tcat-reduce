"""The quasi-steady-state (Briggs-Haldane) lumping engine.

Impose d theta_X / dt = 0 on one surface intermediate X and eliminate it. With one
production term (a step p, forward) and consumption terms (step j forward, and the
producer's own reverse), the balance is LINEAR in theta_X:

    theta_X = k_p m_p / (k_j m_j' + k_-p m_p'),

so the consumer's rate is

    r_j = k_j m_j' theta_X = k_p m_p m_j' / (1 + Q m_p'),      Q = k_-p / k_j,

the Briggs-Haldane form: the rate of ONE merged step p+j with the producer's
constant, divided by a denominator that is bounded below by one for non-negative
coverages. Every consumer constant scales together in this limit -- the fast
intermediate at fixed ratios -- so exactly one parameter goes: (k_p, k_-p, k_j)
-> (k_p, Q). Its two corners are the moves that came before it: Q -> 0 is the
irreversible merge (`merge`), Q -> inf is the equilibrium lump with the vacancy as
a divisor (`lump`), and the fitted Q's interval says which corner the data is in
instead of us choosing.

What sympy does here: derive the eliminated coverage and the reduced rate from the
mass-action mechanism, and CERTIFY that the structured rate law the rewrite emits
(a `rate_law.denominator` block the integrator reads without parsing) is that
expression. The structure is built directly from the step network; sympy is the
witness, so a wrong renumbering or a dropped factor fails a test rather than
shipping.

Prototype scope: one production term, one forward consumer, and optionally the
producer's reverse. Several producers make the numerator a sum (one merged step
per producer-consumer pair sharing a denominator), and several forward consumers
make the denominator constants ratios of step constants -- both representable in
the grammar, neither built yet.
"""

from __future__ import annotations

import copy
import re

import sympy as sp

from tcat_kinetics import mechanism as mech_mod

from . import network


def _monomial(step, side, drop, ads, theta, theta_v, y):
    """The mass-action product of one side of a step, without species `drop`."""
    expr = sp.Integer(1)
    counts = step["reactants"] if side == "left" else step["products"]
    for idx, n in counts.items():
        if idx != drop:
            expr *= theta[ads[idx]] ** n
    sites = step["sites_left"] if side == "left" else step["sites_right"]
    expr *= theta_v ** sites
    gas = step["gas_reactant"] if side == "left" else step["gas_product"]
    if gas:
        expr *= y[gas]
    return expr


def qss_candidates(document: dict) -> list[tuple[str, int, int]]:
    """(intermediate, producer, consumer) triples the engine can act on.

    X qualifies when exactly one step produces it (forward, stoichiometry 1) and
    exactly one OTHER step consumes it (forward, stoichiometry 1). Either step
    may be reversible: the producer's reverse is the Briggs-Haldane denominator
    term, the consumer's reverse the lumped step's reverse (k_-p k_-j / k_j,
    detailed balance on the numerator). Either may carry a thermodynamic-closure
    constraint, which the merged step inherits (its reverse stays derived). An
    EQUILIBRATED step is not a kinetic step and is `lump`'s case; a
    many-producer intermediate is the next engine's.
    """
    mech = mech_mod.from_document(document)
    out = []
    for a, name in enumerate(mech.adsorbates):
        producers = [s for s in mech.steps if a in s["products"] and a not in s["reactants"]]
        consumers = [s for s in mech.steps if a in s["reactants"] and a not in s["products"]]
        if len(producers) != 1 or len(consumers) != 1:
            continue
        p, c = producers[0], consumers[0]
        if p is c or p["equilibrium_index"] is not None or c["equilibrium_index"] is not None:
            continue
        if p["products"][a] != 1 or c["reactants"][a] != 1:
            continue
        if c["reactants"] != {a: 1} or c["sites_left"] or c["gas_reactant"]:
            # The structured law has denominator 1 + Q m_p'. That is the
            # Briggs-Haldane form only when the consumer's forward side is X
            # ALONE; with a co-reactant m_j' the denominator is m_j' + Q m_p',
            # which this grammar cannot write (and which sympy would refuse to
            # certify, but a refused certificate must not ship a wrong child).
            continue
        if p["gas_reactant"] and c["gas_reactant"]:
            continue
        if p["gas_product"] and c["gas_product"]:
            continue
        if any(s["rate_sites"] != s["sites_left"] or s["denominator"] for s in (p, c)):
            continue                      # already a lumped step; not composed twice here
        out.append((name, p["step_number"], c["step_number"]))
    return out


def qss_lump(document: dict, species: str) -> network.Rewrite:
    """Eliminate `species` by the quasi-steady state; emit the Briggs-Haldane child."""
    triples = {x: (p, c) for x, p, c in qss_candidates(document)}
    if species not in triples:
        raise ValueError(
            f"qss: {species!r} is not a single-producer, single-consumer intermediate of a "
            f"plain kinetic pair; candidates here: {sorted(triples)}")
    producer, consumer = triples[species]
    parent = mech_mod.from_document(document)
    p, c = parent.steps[producer - 1], parent.steps[consumer - 1]
    ads = list(parent.adsorbates)
    x = ads.index(species)

    # ---- the structured child ------------------------------------------------
    def counts(side, step, drop):
        return {ads[idx]: n for idx, n in sorted(side.items()) if idx != drop}

    left = counts(p["reactants"], p, x)
    for name, n in counts(c["reactants"], c, x).items():
        left[name] = left.get(name, 0) + n
    right = counts(p["products"], p, x)
    for name, n in counts(c["products"], c, x).items():
        right[name] = right.get(name, 0) + n
    order = {name: k for k, name in enumerate(ads)}
    left = dict(sorted(left.items(), key=lambda kv: order[kv[0]]))
    right = dict(sorted(right.items(), key=lambda kv: order[kv[0]]))
    sites_left = p["sites_left"] + c["sites_left"]
    sites_right = p["sites_right"] + c["sites_right"]
    equation = network._render_equation(p["gas_reactant"] or c["gas_reactant"], left, sites_left,
                                        p["gas_product"] or c["gas_product"], right, sites_right)

    child = copy.deepcopy(document)
    network._strip_lineage(child)
    raw_p = child["mechanism"]["steps"][producer - 1]
    raw_c = child["mechanism"]["steps"][consumer - 1]
    merged = {
        "equation": equation,
        "name": f"{raw_p.get('name', f'step {producer}')} + {raw_c.get('name', f'step {consumer}')}, "
                f"{species} quasi-steady (Briggs-Haldane)",
        "reversible": bool(c["reversible"]),
    }
    closure = next((copy.deepcopy(raw[key]) for raw, key in ((raw_p, "constraint"), (raw_c, "constraint"))
                    if raw.get(key) and raw[key]["kind"] == "thermodynamic_closure"), None)
    if closure and c["reversible"]:
        # The merged step's reverse is k_-p k_-j / k_j, and the cycle constraint
        # that fixed one of those fixes it: derived by closure, as before.
        closure.pop("equilibrated", None)
        closure["notes"] = ((closure.get("notes") or "")
                            + f" Inherited through the quasi-steady state of {species}: the "
                            "lumped reverse k_-p k_-j / k_j is derived, not fitted.").strip()
        merged["constraint"] = closure
    q_name = None
    if p["reversible"]:
        # The producer's reverse consumes X on the product side: its monomial
        # without X is the denominator term, and Q = k_-p / k_j.
        factors = {ads[idx]: n for idx, n in sorted(p["products"].items()) if idx != x}
        if p["sites_right"]:
            factors["*"] = p["sites_right"]
        if p["gas_product"]:
            factors[p["gas_product"]] = 1
        q_name = f"Q{producer}a"
        merged["rate_law"] = {
            "denominator": {
                "constant_term": 1.0,
                "terms": [{"constant": q_name, "factors": factors,
                           "ratio_of": {"numerator": f"k_{producer}", "denominator": f"k{consumer}"}}],
            },
            "notes": (f"quasi-steady state of {species}: k{producer} m_p / (1 + {q_name} m_p'), "
                      f"{q_name} = k_{producer}/k{consumer}; Q -> 0 is the irreversible merge, "
                      "Q -> inf the equilibrium lump"),
        }
    steps = child["mechanism"]["steps"]
    steps[producer - 1] = merged
    del steps[consumer - 1]
    child["mechanism"]["adsorbates"] = [a for a in child["mechanism"]["adsorbates"]
                                        if a["name"] != species]

    lumped_reverse = bool(c["reversible"]) and c["reverse_index"] is not None \
        and c["reverse_index"] < parent.n_constants and closure is None
    rev_name = f"k_{producer}{network.PRIME}"      # k_-p k_-j / k_j: a modified constant
    marks = (["forward"] if "forward" in (raw_p.get("modified") or ()) else []) \
        + (["reverse"] if lumped_reverse else [])
    if marks:
        merged["modified"] = marks

    def child_name(name):
        parsed = network.constant_step(name)
        if parsed is None:
            return name
        step, kind = parsed
        if step == consumer:
            return None
        if step == producer:
            # the child's k_-p is a DIFFERENT quantity (k_-p k_-j / k_j): added, not renamed
            return network._keep_prime(name, f"k{producer}") if kind == "forward" else None
        if step > consumer:
            step -= 1
        return network._keep_prime(name, {"forward": f"k{step}", "reverse": f"k_{step}", "equilibrium": f"K{step}",
                "denominator": f"Q{step}{name.rstrip(network.PRIME)[-1] if name.rstrip(network.PRIME)[-1].isalpha() else ''}"}[kind])

    renamed, removed = {}, []
    for name in parent.constant_names:
        new = child_name(name)
        if new is None:
            removed.append(name)
        else:
            renamed[name] = new
    declared = network._declared(document)
    params = []
    for e in document.get("free_parameters", []):
        new = child_name(e["name"])
        if new is None:
            continue
        e = copy.deepcopy(e); e["name"] = new
        params.append(e)
        if new.rstrip(network.PRIME) == f"k{producer}" and lumped_reverse:
            # packed by the parser right after the forward, BEFORE the denominator constant
            rev_p, rev_c, fwd_c = (declared.get(f"k_{producer}", {}), declared.get(f"k_{consumer}", {}),
                                   declared.get(f"k{consumer}", {}))
            entry = {"name": rev_name,
                     "description": f"reverse of the lumped step, k_{producer} k_{consumer} / k{consumer} "
                                    f"of the parent (detailed balance on the Briggs-Haldane numerator)"}
            if all(x.get("bounds") for x in (rev_p, rev_c, fwd_c)):
                entry["bounds"] = [float(rev_p["bounds"][0]) + float(rev_c["bounds"][0]) - float(fwd_c["bounds"][1]),
                                   float(rev_p["bounds"][1]) + float(rev_c["bounds"][1]) - float(fwd_c["bounds"][0])]
            params.append(entry)
        if new.rstrip(network.PRIME) == f"k{producer}" and q_name:
            rev, fwd_c = declared.get(f"k_{producer}", {}), declared.get(f"k{consumer}", {})
            q = {"name": q_name, "description": f"Briggs-Haldane ratio k_{producer}/k{consumer} "
                                                f"of the parent, from the quasi-steady state of {species}"}
            if rev.get("bounds") and fwd_c.get("bounds"):
                q["bounds"] = [float(rev["bounds"][0]) - float(fwd_c["bounds"][1]),
                               float(rev["bounds"][1]) - float(fwd_c["bounds"][0])]
            units = network._units_ratio(rev.get("units"), fwd_c.get("units"))
            if units:
                q["units"] = units
            params.append(q)
    child["free_parameters"] = params
    if network.is_joint(document):
        child["free_parameters"] = network.joint_free_parameters(
            document, child_name, dropped_adsorbates=(species,), q_names=(q_name,) if q_name else ())
    child["spec_id"] = f"{document['spec_id']}-qss{producer}{consumer}"
    child["name"] = (f"{document.get('name', document['spec_id'])}; {species} quasi-steady, "
                     f"steps {producer} and {consumer} merged")
    child_mech = mech_mod.from_document(child)
    assert network.is_joint(document) or child_mech.constant_names == tuple(e["name"] for e in params), (
        child_mech.constant_names, [e["name"] for e in params])
    added = ((q_name,) if q_name else ()) + ((rev_name,) if lumped_reverse else ())
    lineage = {}
    if q_name:
        lineage[q_name] = {"kind": "ratio", "of": [f"k_{producer}", f"k{consumer}"]}
    if lumped_reverse:
        lineage[rev_name] = {"kind": "product", "of": [f"k_{producer}", f"k_{consumer}"],
                                    "over": [f"k{consumer}"]}
    network.record_lineage(child, renamed, lineage)

    # ---- sympy: derive, and certify the structure ------------------------------
    relation, eliminated, law = symbolic_qss(document, species)
    certified = _certify(child_mech, producer, law, ads, x)

    derivation = (f"quasi-steady state of {species}: d theta/dt = 0 solved for its coverage and "
                  f"substituted; steps {producer} ({p['name']}) and {consumer} ({c['name']}) become "
                  f"'{equation}' with rate k{producer} m_p"
                  + (f" / (1 + {q_name} m_p'), {q_name} = k_{producer}/k{consumer}" if q_name else "")
                  + f"; {species} removed; {parent.n_constants} -> {child_mech.n_constants} free constants"
                  + ("" if certified else " [sympy could not certify the structured law]"))
    return network.Rewrite(move="qss", steps=(producer, consumer), document=child,
                           derivation=derivation, removed=tuple(removed), added=added,
                           renamed=renamed, relations=(relation,), eliminated=eliminated,
                           rate_law=law)


def symbolic_qss(document: dict, species: str):
    """theta_X from d theta_X/dt = 0, and every other step's rate with it substituted."""
    mech = mech_mod.from_document(document)
    ads = list(mech.adsorbates)
    theta = {name: sp.Symbol(f"theta_{network._safe(name)}", positive=True) for name in ads}
    y = {name: sp.Symbol(f"y_{network._safe(name)}", positive=True) for name in mech.gas}
    theta_v = 1 - sum(theta.values())
    x = ads.index(species)
    k = {}
    rates = {}
    for step in mech.steps:
        i = step["step_number"]
        kf = k.setdefault(f"k{i}", sp.Symbol(f"k{i}", positive=True))
        fwd = kf * _monomial(step, "left", None, ads, theta, theta_v, y)
        rate = fwd
        if step["reverse_index"] is not None:
            kr = k.setdefault(f"k_{i}", sp.Symbol(f"k_{i}", positive=True))
            rate = fwd - kr * _monomial(step, "right", None, ads, theta, theta_v, y)
        rates[step["name"]] = (step, rate)
    balance = sp.Integer(0)
    for step, rate in rates.values():
        balance += (step["products"].get(x, 0) - step["reactants"].get(x, 0)) * rate
    solutions = sp.solve(sp.expand(balance), theta[species], dict=True)
    if not solutions:
        return f"{sp.sstr(balance)} = 0", {}, {}
    solution = solutions[0] if len(solutions) == 1 else network._physical_branch(solutions, theta, y, k)
    if solution is None:                    # several roots and no single physical one
        return f"{sp.sstr(sp.expand(balance))} = 0", {}, {}
    eliminated = {str(theta[species]): sp.sstr(sp.simplify(solution[theta[species]]))}
    law = {name: sp.sstr(sp.simplify(rate.subs(solution)))
           for name, (step, rate) in rates.items()
           if step["reactants"].get(x, 0) or step["products"].get(x, 0)}
    return f"{sp.sstr(sp.expand(balance))} = 0", eliminated, law


def _certify(child, producer, law, ads, x) -> bool:
    """Does the structured rate law of the merged step equal sympy's reduced rate?

    The exact quasi-steady balance is QUADRATIC in theta_X (the vacancy in the
    producer's reverse contains theta_X itself); the Briggs-Haldane structure is
    its fast-intermediate LIMIT, k_-p = Q k_j with k_j -> inf, where theta_X -> 0
    and the quadratic term dies. Certified NUMERICALLY at that limit: sympy's
    exact reduced rate at k_j = 10^14 against the structured law, at fixed
    interior points, to a relative 1e-8 (the finite-k correction is ~1/k_j:
    measured 4.7e-9, 4.7e-11, 4.7e-13 at 10^8, 10^10, 10^12). A symbolic `limit` of the surd is
    fragile and slow; numbers at the limit are neither.
    """
    import random

    step = child.steps[producer - 1]
    consumer_name = next((n for n in law if n != step["name"]
                          and n != child.document["mechanism"]["steps"][producer - 1]["name"]), None)
    if consumer_name is None:
        return False
    reduced = sp.sympify(law[consumer_name])
    by_name = {str(sym): sym for sym in reduced.free_symbols}
    if f"k{producer}" not in by_name:
        return False
    consumer_k = next((sym for name, sym in by_name.items()
                       if re.fullmatch(r"k\d+", name) and name != f"k{producer}"), None)
    if consumer_k is None:
        return False
    rng = random.Random(1)
    for _ in range(4):
        theta = {ads[i]: rng.uniform(0.02, 0.2) for i in range(len(ads)) if i != x}
        theta[ads[x]] = 0.0
        theta_v = 1 - sum(theta.values())
        y = {name: rng.uniform(0.01, 0.3) for name in child.gas}
        kp, kj, Q = 10 ** rng.uniform(-1, 3), 1e14, 10 ** rng.uniform(-2, 2)
        k_rev_c = 10 ** rng.uniform(-1, 2)            # the consumer's reverse, if it has one
        # EXACT rationals into sympy, never floats: the surd cancels to ~1e-28 of
        # its terms at k_j = 1e14, and a 15-digit Float input turns that into
        # noise (measured: 3e-2 relative from floats, 5e-13 from rationals).
        R = sp.Rational
        numbers = {by_name[f"k{producer}"]: R(kp), consumer_k: R(int(kj))}
        if f"k_{producer}" in by_name:
            numbers[by_name[f"k_{producer}"]] = R(Q) * R(int(kj))
        consumer_rev = next((sym for name, sym in by_name.items()
                             if re.fullmatch(r"k_\d+", name) and name != f"k_{producer}"), None)
        if consumer_rev is not None:
            numbers[consumer_rev] = R(k_rev_c)
        for name, sym in by_name.items():
            if name.startswith("theta_"):
                species = next(a for a in ads if f"theta_{network._safe(a)}" == name)
                numbers[sym] = R(theta[species])
            elif name.startswith("y_"):
                numbers[sym] = R(y[name[2:]])
        exact = float(reduced.subs(numbers).evalf(80))
        # the structured law, evaluated the way the integrator does
        value = kp
        for idx, n in step["reactants"].items():
            value *= theta[child.adsorbates[idx]] ** n
        value *= theta_v ** step["rate_sites"]
        if step["gas_reactant"]:
            value *= y[step["gas_reactant"]]
        if step["reverse_index"] is not None and consumer_rev is not None:
            # reversible Briggs-Haldane: the numerator carries K_rev Pr with K_rev = Q k_-j
            rev = Q * k_rev_c
            for idx, n in step["products"].items():
                rev *= theta[child.adsorbates[idx]] ** n
            rev *= theta_v ** step["sites_right"]
            if step["gas_product"]:
                rev *= y[step["gas_product"]]
            value -= rev
        if step["denominator"]:
            den = step["denominator"]["constant_term"]
            for term in step["denominator"]["terms"]:
                t = Q
                for idx, n in term.get("adsorbates", {}).items():
                    t *= theta[child.adsorbates[idx]] ** n
                if term.get("sites"):
                    t *= theta_v ** term["sites"]
                if "gas" in term:
                    t *= y[term["gas"][0]] ** term["gas"][1]
                den += t
            value /= den
        if abs(exact - value) > 1e-8 * max(abs(value), 1e-300):   # the finite-k gap is ~1/k_j
            return False
    return True
