"""Which limits a fit's uncertainty evidence suggests.

The fit artifact records, per run, the local manifold at the optimum
(`geometry.flat_directions`: what each flat singular direction is MADE OF, as
loadings on the constants). A flat direction is the linearised statement that
the data cannot tell one combination of constants from another; a limit of the
model in that direction is the reduction the data is asking for (Transtrum &
Qiu 2014).

THE PROPOSER is `candidates_from_evidence`: every move of the grammar is
enumerated with its own limit direction, and each is scored by the residual's
relative sensitivity along that direction at the optimum
(`direction_sensitivity`, `rank_moves`). That reading is rotation-invariant
over the null space and blind to the sign of a singular vector, which is what
the loadings reading below is not (see the comment above `SENSITIVITY_CUT`).

The loadings reading (`proposals_for_loadings`) is Maiwald et al. 2016's table
for mass action, kept for the REPORT: it says what a flat direction the
sensitivity reading finds no move for would have meant, so the reader is told
what the data wanted that this method does not take.

    k_i and k_-i loaded together, same sign, comparable weight
        -> the data sees only their RATIO: equilibrate(i)
    k_-i loaded alone (or dominant)
        -> the reverse is not seen; NOT a move (k_-i -> 0 breaks thermodynamic
           closure): recorded, with the consistent alternatives named
    k_i loaded alone on an irreversible step that consumes a quasi-steady
    intermediate
        -> the step's speed is not seen: merge(producer, i)
    K_i of an equilibrated step and k_j of the step that consumes its product,
    loaded with OPPOSITE signs
        -> the data sees only the product K_i k_j: lump(i, j)
    k_i loaded alone otherwise
        -> recorded as `unsupported_limit` so the report says what the data wanted
    k_i and k_-i loaded with opposite signs
        -> the ratio is what moves, at fixed product; no limit of ours; recorded

Nothing here integrates anything or touches a store.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import network

#: How many candidates are refitted per rung, flattest direction first, when the
#: run does not say. Changing it changes which reduction wins, so a value other
#: than this one is the hashed `max_candidates` parameter (contract 0.13.0, PI
#: 2026-12-18), never an edit here: editing this constant would change what every
#: id minted without the parameter means. The PI made it an argument after a Pd
#: ladder ranked `equilibrate(3)` seventh of nine proposed moves and four
#: candidates never reached it.
MAX_CANDIDATES = 4

#: Loadings on k_i and k_-i count as "comparable" inside this ratio band.
COMOVING_RATIO = (0.5, 2.0)

# There is deliberately NO `irreversible` move. k_-i -> 0 sets K_i -> inf for one
# step alone, which breaks the cycle constraint prod K_i = K_overall that
# thermodynamic closure enforces; in an unconstrained per-temperature fit the
# violation is invisible and the gate let it through twice on the first ladder
# (2026-09-28). A lone reverse loading is recorded as an unsupported limit
# naming the consistent alternatives: equilibrate the step, or reduce on a
# closure-constrained specification where the reverse is derived.


@dataclass(frozen=True)
class Candidate:
    move: str
    steps: tuple[int, ...]
    #: Where it came from: which run, which flat direction (index and loadings),
    #: or the ensemble's marginal verdict. Read by the report, never rewritten.
    proposed_from: dict = field(default_factory=dict, compare=False, hash=False)

    @property
    def key(self) -> tuple:
        return (self.move, self.steps)


def _bare(name: str) -> str:
    return name[6:] if name.startswith("log10_") else name


_PHYSICAL_STEP = re.compile(r"^(log10A|Ea|dSact|dHact)_(k\d+'?)$")
_PHYSICAL_ADS = re.compile(r"^(dH|dS)_(.+\*)$")


def joint_loadings(loadings: dict[str, float]) -> tuple[dict[str, float], dict[str, float]]:
    """A JOINT fit's flat direction, read into the per-temperature vocabulary.

    A joint parameter belongs to a step ((prefactor, barrier) of its forward
    constant) or to an adsorbate ((dH, dS) of its coverage). A step whose
    prefactor or barrier is unresolved has an unresolved SPEED and a resolved
    equilibrium constant -- at every temperature its k_i and k_-i move together
    at fixed K_i -- so the loading is written on both, same sign: the
    equilibrate rule reads it. An adsorbate whose thermochemistry is unresolved
    is returned separately: the data does not see that species' coverage, and
    `proposals_for_loadings` tries the quasi-steady state on it.
    """
    per_step: dict[str, float] = {}
    per_adsorbate: dict[str, float] = {}
    for name, w in loadings.items():
        m = _PHYSICAL_STEP.match(name)
        if m:
            k = m.group(2)
            per_step[k] = per_step.get(k, 0.0) + float(w)
            per_step["k_" + k[1:]] = per_step.get("k_" + k[1:], 0.0) + float(w)
            continue
        m = _PHYSICAL_ADS.match(name)
        if m:
            per_adsorbate[m.group(2)] = per_adsorbate.get(m.group(2), 0.0) + abs(float(w))
    return per_step, per_adsorbate


def _step_table(document: dict) -> dict[int, dict]:
    return {i + 1: s for i, s in enumerate(document["mechanism"]["steps"])}


def proposals_for_loadings(document: dict, loadings: dict[str, float], source: dict
                           ) -> tuple[list[Candidate], list[dict]]:
    """Read one direction's loadings into candidates and unsupported limits."""
    steps = _step_table(document)
    pairs = {c: p for p, c, _x in network.mergeable_pairs(document)}
    by_step: dict[int, dict[str, float]] = {}
    unresolved_adsorbates: dict[str, float] = {}
    if network.is_joint(document):
        loadings, unresolved_adsorbates = joint_loadings(loadings)
    for name, w in loadings.items():
        parsed = network.constant_step(_bare(name))
        if parsed is None:
            continue                                     # log10_scale and the like
        step, kind = parsed
        by_step.setdefault(step, {})[kind] = float(w)

    candidates, unsupported = [], []
    # Cross-step first: an equilibrated step's K and its consumer's k loaded with
    # OPPOSITE signs at comparable weight is the product K_i k_j, and `lump` is
    # that limit. Consumed here so the two steps are not then read one by one.
    # Quasi-steady intermediate (Briggs-Haldane): the constants that CONSUME X --
    # the producer's reverse and the consumer's forward -- loaded together with
    # the SAME sign is the fast-intermediate limit at fixed ratio; qss(X) is
    # that limit, and it is read before the per-step rules consume the pair.
    from . import qss as _qss

    for (species, p_, c_) in _qss.qss_candidates(document):
        if species in unresolved_adsorbates:
            # joint evidence: the species' (dH, dS) are not seen, so neither is
            # its coverage -- the quasi-steady state is the limit that says so
            candidates.append(Candidate("qss", (p_, c_),
                                        source | {"loadings": {f"dG_{species}": unresolved_adsorbates[species]},
                                                  "species": species}))
            by_step.pop(p_, None)
            by_step.pop(c_, None)
            continue
        rev = by_step.get(p_, {}).get("reverse")
        kj = by_step.get(c_, {}).get("forward")
        if rev is None or kj is None or rev * kj <= 0:
            continue
        ratio = abs(rev / kj)
        if COMOVING_RATIO[0] <= ratio <= COMOVING_RATIO[1]:
            candidates.append(Candidate("qss", (p_, c_),
                                        source | {"loadings": {f"k_{p_}": rev, f"k{c_}": kj},
                                                  "species": species}))
            by_step[p_].pop("reverse", None)
            by_step.pop(c_, None)
    lumpable = {(p, c) for p, c, _x in network.lumpable_pairs(document)}
    for (p_, c_) in sorted(lumpable):
        K = by_step.get(p_, {}).get("equilibrium")
        kj = by_step.get(c_, {}).get("forward")
        if K is None or kj is None or K * kj >= 0:
            continue
        ratio = abs(K / kj)
        if COMOVING_RATIO[0] <= ratio <= COMOVING_RATIO[1]:
            candidates.append(Candidate("lump", (p_, c_),
                                        source | {"loadings": {f"K{p_}": K, f"k{c_}": kj}}))
            by_step.pop(p_, None)
            by_step.pop(c_, None)
    for i, load in sorted(by_step.items()):
        step = steps[i]
        f, r = load.get("forward"), load.get("reverse")
        if "equilibrium" in load:
            unsupported.append({"step": i, "loadings": load, "source": source,
                                "limit": f"K{i} alone: no further limit of an equilibrated step"})
            continue
        if step.get("constraint"):
            kind = step["constraint"]["kind"]
            if kind == "thermodynamic_closure" and not step["constraint"].get("equilibrated") \
                    and f is not None:
                # the reverse is derived, so the forward alone IS the step's speed:
                # not seen -> quasi-equilibrated with K fixed by closure
                candidates.append(Candidate("equilibrate", (i,), source | {"loadings": load}))
                continue
            unsupported.append({"step": i, "loadings": load, "source": source,
                                "limit": f"step {i} carries a {kind} constraint; its reverse is "
                                         "not a free constant"})
            continue
        if f is not None and r is not None:
            ratio = abs(f / r) if r else float("inf")
            if f * r > 0 and COMOVING_RATIO[0] <= ratio <= COMOVING_RATIO[1]:
                candidates.append(Candidate("equilibrate", (i,), source | {"loadings": load}))
                continue
            if f * r < 0 and COMOVING_RATIO[0] <= ratio <= COMOVING_RATIO[1]:
                unsupported.append({"step": i, "loadings": load, "source": source,
                                    "limit": f"k{i} and k_{i} move oppositely: the ratio K{i} is "
                                             "what the data does not see, at fixed product"})
                continue
        if r is not None and (f is None or abs(f) < abs(r) / COMOVING_RATIO[1]):
            unsupported.append({"step": i, "loadings": load, "source": source,
                                "limit": f"k_{i} -> 0 (irreversible step {i}) would set K{i} -> inf "
                                         "alone and break thermodynamic closure; not a move -- "
                                         "equilibrate the step, or reduce on a closure-constrained "
                                         "specification where the reverse is derived"})
            continue
        if f is not None:
            if not step.get("reversible") and i in pairs:
                candidates.append(Candidate("merge", (pairs[i], i), source | {"loadings": load}))
                continue
            unsupported.append({"step": i, "loadings": load, "source": source,
                                "limit": f"k{i} -> 0 would remove step {i}, which is a route "
                                         "rather than a parameter; not a move of this method"})
    return candidates, unsupported


# ------------------------------------------- the direction-sensitivity reading
#
# Reading moves off the LOADINGS of individual flat singular vectors (above) is
# fragile in exactly the case that matters: a null space of dimension five is
# spanned by five vectors whose individual orientations are arbitrary, so which
# constants "load together" on any one of them is a rotation, not a fact --
# and the sign of a lone loading is meaningless, which is how the 2026-09-29
# per-temperature ladder read "k5 -> 0 removes a route" off a direction whose
# only physical limit is k5 -> inf, refused it, and proposed two limits the
# data resisted (equilibrate(2) at cost 1.30, equilibrate(1) at 1.32). The
# rotation-invariant reading is to score each MOVE by the residual sensitivity
# of its OWN direction: a limit the data cannot see is one along which the
# Jacobian is (nearly) null, whatever basis the SVD happened to return.

#: A move is proposed when its direction's relative sensitivity is below this;
#: the same cut `derivcheck.solution_geometry` calls a flat direction.
SENSITIVITY_CUT = 0.05

#: Below this the data cannot see a move's direction at all -- it is the float
#: floor of ||J d||/||d||/sigma_1, not a measurement -- so two moves under it
#: are TIED, and the tie is broken by what each leaves possible (`winner_key`).
#: Measured 2026-09-30 on a joint TST parent: an equilibration beat a species
#: limit by a difference at the fourteenth decimal and, because the grammar
#: writes no species limit beside an equilibrated step, ended the ladder one rung
#: later.
SENSITIVITY_TIE = 1e-10

#: Among tied moves, the one that keeps the most later moves writable first: a
#: species limit leaves every step move and every other species limit open; a
#: merge or lump removes one step; an equilibration blocks later species limits.
MOVE_PREFERENCE = {"vanish": 0, "qss": 1, "merge": 1, "lump": 1, "equilibrate": 2}


def winner_key(move: str, sensitivity: float, ratio: float) -> tuple:
    """How the ladder orders ACCEPTED candidates: the move the data is most blind
    to, with moves below `SENSITIVITY_TIE` tied and the tie broken by
    `MOVE_PREFERENCE`, then by the residual ratio."""
    blind = sensitivity < SENSITIVITY_TIE
    return (0.0 if blind else sensitivity, MOVE_PREFERENCE.get(move, 3) if blind else 0, ratio)


@dataclass(frozen=True)
class Move:
    move: str
    steps: tuple[int, ...]
    #: The limit's direction in the parent's parameter space, by NAME: the
    #: constants sent to their limit, with their sign (+ up, - down).
    direction: dict
    note: str = ""

    @property
    def key(self) -> tuple:
        return (self.move, self.steps)


def _speed_name(document: dict, forward: str) -> str | None:
    """The joint parameter that moves a step's SPEED at fixed K: its prefactor
    (Arrhenius) or activation entropy (TST); None when neither is free."""
    declared = {p["name"] for p in document.get("free_parameters", [])}
    for prefix in ("log10A", "dSact"):
        if f"{prefix}_{forward}" in declared:
            return f"{prefix}_{forward}"
    return None


def enumerate_moves(document: dict) -> list[Move]:
    """Every move the grammar can name on this document, with its direction.

    Per-temperature vocabulary: the constants. Joint vocabulary: the physical
    parameters -- a step's speed at fixed K is its prefactor (or activation
    entropy), and a reverse constant is derived, so "k_-p -> inf at fixed K_p"
    is "k_p -> inf", the same prefactor.
    """
    joint = network.is_joint(document)
    steps = _step_table(document)
    moves: list[Move] = []
    consumed: set[tuple] = set()
    # Species limits: a coverage taken to zero with every term carrying it
    # fast; on a joint document the direction is the species' enthalpy going
    # to +inf with every transition state fixed. On a document that already has one, the step moves would
    # renumber the steps its references name, so only species limits remain.
    species_moves = [
        Move("vanish", (x,), network.vanish_direction(document, x),
             note=("the saturated surface: every site-consuming term fast, theta_* -> 0"
                   if x == "*" else f"{x} quasi-steady: every term carrying it fast, theta -> 0"))
        for x, _ref in network.vanishable_species(document)]
    if document.get("mechanism", {}).get("quasi_steady"):
        return species_moves

    def speed(i: int, reverse: bool = False) -> dict:
        if joint:
            name = _speed_name(document, f"k{i}")
            return {name: 1.0} if name else {}
        return {f"k_{i}" if reverse else f"k{i}": 1.0}

    for i, step in steps.items():
        constraint = step.get("constraint") or {}
        if constraint.get("kind") == "equilibrated" or constraint.get("equilibrated"):
            continue
        if constraint.get("kind") == "thermodynamic_closure":
            # the reverse is derived: the forward alone is the step's speed
            moves.append(Move("equilibrate", (i,), speed(i),
                              note="K fixed by closure; the forward alone goes to its limit"))
            continue
        if step.get("reversible"):
            d = speed(i) if joint else {f"k{i}": 1.0, f"k_{i}": 1.0}
            moves.append(Move("equilibrate", (i,), d))
    for p, c, x in network.mergeable_pairs(document):
        moves.append(Move("merge", (p, c), speed(c), note=f"{x} quasi-steady, its consumer instantaneous"))
        consumed.add(("merge", (p, c)))
    from . import qss as _qss

    vanishable = {x for x, _ref in network.vanishable_species(document)}
    for x, p, c in _qss.qss_candidates(document):
        if x in vanishable:
            # the same Briggs-Haldane limit as vanish(x) (w_x from x's balance is
            # (k_p m_p + k_-c m_c') / (k_-p + k_c) whatever the grammar calls it),
            # and only vanish composes with later species limits
            continue
        if joint:
            d = {}
            for name in (_speed_name(document, f"k{p}"), _speed_name(document, f"k{c}")):
                if name:
                    d[name] = 1.0
        else:
            d = {f"k{c}": 1.0}
            if steps[p].get("reversible") and not (steps[p].get("constraint") or {}):
                d[f"k_{p}"] = 1.0
        if d and not (("merge", (p, c)) in consumed and d == speed(c)):
            moves.append(Move("qss", (p, c), d, note=f"{x} quasi-steady (Briggs-Haldane)"))
    if not joint:
        for p, c, x in network.lumpable_pairs(document):
            moves.append(Move("lump", (p, c), {f"K{p}": -1.0, f"k{c}": 1.0},
                              note=f"K{p} -> 0, k{c} -> inf at fixed product; {x} removed"))
    # A species limit whose direction IS a step move's (a one-producer,
    # irreversible-one-consumer intermediate: vanish(CO2*) == merge(4, 5)) is
    # the same limit written with more machinery; the step move is kept.
    taken = [m.direction for m in moves]
    return moves + [m for m in species_moves if m.direction not in taken]


def direction_sensitivity(jacobians, names: list[str], direction: dict) -> float:
    """``||J d|| / ||d|| / sigma_1`` over the stacked Jacobians: the residual's
    relative sensitivity along the move's direction. Zero is a limit the data
    cannot see at all; NaN when the direction touches a column the fit could
    not differentiate."""
    d = np.zeros(len(names))
    for name, w in direction.items():
        if name not in names:
            return float("nan")
        d[names.index(name)] = float(w)
    if not np.any(d):
        return float("nan")
    stacked = np.vstack([np.asarray(j, dtype=float) for j in jacobians])
    cols = np.nonzero(d)[0]
    if not np.isfinite(stacked[:, cols]).all():
        return float("nan")
    finite = np.where(np.isfinite(stacked), stacked, 0.0)
    sigma_1 = float(np.linalg.svd(finite, compute_uv=False)[0])
    if sigma_1 <= 0:
        return float("nan")
    return float(np.linalg.norm(finite @ d) / np.linalg.norm(d) / sigma_1)


def rank_moves(document: dict, jacobians, names: list[str]) -> list[dict]:
    """Every grammar move with its sensitivity, least sensitive first."""
    rows = []
    for m in enumerate_moves(document):
        s = direction_sensitivity(jacobians, names, m.direction)
        rows.append({"move": m.move, "steps": list(m.steps), "direction": dict(m.direction),
                     "sensitivity": s, "note": m.note})
    rows.sort(key=lambda r: (np.isnan(r["sensitivity"]), r["sensitivity"]))
    for k, r in enumerate(rows):
        r["rank"] = k
        r["proposed"] = bool(np.isfinite(r["sensitivity"]) and r["sensitivity"] < SENSITIVITY_CUT)
    return rows


def unexplained_flat_directions(document: dict, report: dict, moves: list[Move],
                                names: list[str], *, cut: float = 0.5) -> list[dict]:
    """The parent's flat directions no grammar move projects onto (|cos| < cut):
    what the data does not see that this method has no limit for -- the
    2026-09-29 example is the S1-speed-against-S2-speed trade."""
    out = []
    dirs = []
    for m in moves:
        d = np.zeros(len(names))
        for name, w in m.direction.items():
            if name in names:
                d[names.index(name)] = w
        if np.any(d):
            dirs.append((m, d / np.linalg.norm(d)))
    sources = []
    for run in report.get("runs", []):
        for k, loadings in enumerate(run.get("geometry", {}).get("flat_directions", [])):
            sources.append((run.get("label"), k, loadings))
    if "runs" not in report:
        for k, loadings in enumerate((report.get("geometry") or {}).get("flat_directions", [])):
            sources.append(("joint", k, loadings))
    for label, k, loadings in sources:
        v = np.zeros(len(names))
        for name, w in loadings.items():
            if _bare(name) in names:
                v[names.index(_bare(name))] = float(w)
        if not np.any(v):
            continue
        v = v / np.linalg.norm(v)
        best = max(((abs(float(v @ d)), m) for m, d in dirs), key=lambda t: t[0], default=(0.0, None))
        if best[0] < cut:
            # what the loadings reading would have said about it, for the reader
            found, extra = proposals_for_loadings(document, loadings, {"run": label, "index": k})
            reading = [f"{c.move}{c.steps}" for c in found] + [u["limit"] for u in extra]
            out.append({"run": label, "index": k, "loadings": loadings,
                        "closest_move": None if best[1] is None else f"{best[1].move}{best[1].steps}",
                        "cosine": best[0],
                        "reading": reading,
                        "limit": "a flat direction no move of this method takes"
                                 + (": " + "; ".join(reading) if reading else "")})
    return out


def candidates_from_evidence(document: dict, evidence, report: dict | None = None, *,
                             max_candidates: int = MAX_CANDIDATES
                             ) -> tuple[list[Candidate], list[dict], list[dict]]:
    """Candidates by direction sensitivity: ``(candidates, ranking, unexplained)``.

    The ranking carries EVERY grammar move with its sensitivity, proposed or
    not, so the report says what each limit would cost to first order; the
    candidates are the ``max_candidates`` least sensitive ones below
    `SENSITIVITY_CUT`. If none is below the cut the least sensitive one is
    still proposed: the refit is the verdict, and a ladder that proposes
    nothing says less than one that measures the cheapest limit's cost.
    """
    names = list(evidence.parameter_names)
    ranking = rank_moves(document, evidence.jacobians(), names)
    chosen = [r for r in ranking if r["proposed"]][:max_candidates]
    if not chosen and ranking and np.isfinite(ranking[0]["sensitivity"]):
        chosen = ranking[:1]
    candidates = [Candidate(r["move"], tuple(r["steps"]),
                            {"kind": "direction_sensitivity", "sensitivity": r["sensitivity"],
                             "rank": r["rank"], "direction": r["direction"]})
                  for r in chosen]
    unexplained = unexplained_flat_directions(document, report, enumerate_moves(document), names) \
        if report is not None else []
    return candidates, ranking, unexplained
