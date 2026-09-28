"""Which limits a fit's uncertainty evidence suggests.

The fit artifact already records, per run, the local manifold at the optimum
(`geometry.flat_directions`: what each flat singular direction is MADE OF, as
loadings on the constants) and, in the ensemble, the marginal verdicts
(`identifiability.not_identifiable`). A flat direction is the linearised
statement that the data cannot tell one combination of constants from another;
a limit of the model in that direction is the reduction the data is asking for
(Transtrum & Qiu 2014). This module reads those loadings into MOVES.

The reading is Maiwald et al. 2016's table for mass action:

    k_i and k_-i loaded together, same sign, comparable weight
        -> the data sees only their RATIO: equilibrate(i)
    k_-i loaded alone (or dominant)
        -> the reverse is not seen: irreversible(i)
    k_i loaded alone on an irreversible step that consumes a quasi-steady
    intermediate
        -> the step's speed is not seen: merge(producer, i)
    K_i of an equilibrated step and k_j of the step that consumes its product,
    loaded with OPPOSITE signs
        -> the data sees only the product K_i k_j: lump(i, j)
    k_i loaded alone otherwise
        -> the limit is "remove the step", which is not a move; recorded as
           `unsupported_limit` so the report says what the data wanted
    k_i and k_-i loaded with opposite signs
        -> the ratio is what moves, at fixed product; no limit of ours; recorded

The sign of a flat direction is arbitrary (v and -v are one direction), and it
does not matter here: for each move the OPPOSITE limit is "remove the step",
so the move is determined by which constants load, not by which way. Whether
the data actually prefers the limit we can take is what the refit measures, and
the 1-D scan `score.direction_scan` records for the reader.

Nothing here integrates anything or touches a store.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import network

#: Constant of the `limit-ladder` method, not a parameter: how many candidates
#: are refitted per rung, flattest direction first. Changing it changes which
#: reduction wins, which is why it is not a knob (CLAUDE.md fragile 22).
MAX_CANDIDATES = 4

#: Loadings on k_i and k_-i count as "comparable" inside this ratio band.
COMOVING_RATIO = (0.5, 2.0)

#: `irreversible(i)` sets k_-i -> 0, i.e. K_i -> inf for that step alone, which
#: breaks the cycle constraint prod K_i = K_overall that thermodynamic closure
#: enforces. In an unconstrained per-temperature fit the violation is invisible
#: and the gate lets it through (it did, twice, on the notebook's first ladder).
#: OFF by default from 2026-09-28 (PI): a lone reverse loading is recorded as an
#: unsupported limit naming the consistent alternatives -- equilibrate the step,
#: or reduce on a closure-constrained specification where the reverse is derived.
PROPOSE_IRREVERSIBLE = False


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


def _step_table(document: dict) -> dict[int, dict]:
    return {i + 1: s for i, s in enumerate(document["mechanism"]["steps"])}


def proposals_for_loadings(document: dict, loadings: dict[str, float], source: dict
                           ) -> tuple[list[Candidate], list[dict]]:
    """Read one direction's loadings into candidates and unsupported limits."""
    steps = _step_table(document)
    pairs = {c: p for p, c, _x in network.mergeable_pairs(document)}
    by_step: dict[int, dict[str, float]] = {}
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
            unsupported.append({"step": i, "loadings": load, "source": source,
                                "limit": f"step {i} carries a {step['constraint']['kind']} "
                                         "constraint; its reverse is not a free constant"})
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
            if PROPOSE_IRREVERSIBLE:
                candidates.append(Candidate("irreversible", (i,), source | {"loadings": load}))
            else:
                unsupported.append({"step": i, "loadings": load, "source": source,
                                    "limit": f"k_{i} -> 0 (irreversible step {i}) would set K{i} "
                                             "-> inf alone and break thermodynamic closure; not "
                                             "proposed by default -- equilibrate the step, or reduce "
                                             "on a closure-constrained specification"})
            continue
        if f is not None:
            if not step.get("reversible") and i in pairs:
                candidates.append(Candidate("merge", (pairs[i], i), source | {"loadings": load}))
                continue
            unsupported.append({"step": i, "loadings": load, "source": source,
                                "limit": f"k{i} -> 0 would remove step {i}, which is a route "
                                         "rather than a parameter; not a move of this method"})
    return candidates, unsupported


def candidates_from_report(document: dict, report: dict, ensemble: dict | None = None, *,
                           max_candidates: int = MAX_CANDIDATES
                           ) -> tuple[list[Candidate], list[dict]]:
    """Every distinct (move, steps) the evidence suggests, flattest first.

    Order: each run's flat directions from the flattest (the LAST entry --
    `solution_geometry` lists them in descending singular value), then the
    ensemble's marginal `not_identifiable` names as single loadings. One
    candidate per (move, steps); capped at ``max_candidates``.
    """
    seen: set[tuple] = set()
    candidates: list[Candidate] = []
    unsupported: list[dict] = []

    def take(found, extra):
        for c in found:
            if c.key not in seen:
                seen.add(c.key)
                candidates.append(c)
        unsupported.extend(extra)

    for run in report.get("runs", []):
        directions = list(run.get("geometry", {}).get("flat_directions", []))
        for k, loadings in reversed(list(enumerate(directions))):
            source = {"kind": "flat_direction", "run": run.get("label"), "index": k}
            take(*proposals_for_loadings(document, loadings, source))
    for name in (ensemble or {}).get("identifiability", {}).get("not_identifiable", []):
        source = {"kind": "not_identifiable", "name": name}
        take(*proposals_for_loadings(document, {_bare(name): 1.0}, source))
    return candidates[:max_candidates], unsupported
