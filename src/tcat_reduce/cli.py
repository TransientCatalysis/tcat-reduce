"""`tcat-reduce`: the conforming shell over network / propose / score.

    tcat-reduce --in <model-spec> --in <fit of that spec> --param method=limit-ladder
    tcat-reduce ... --target-parameters 6        # walk accepted rungs down to six

Input 0 is the mechanism, input 1 the fit that is the evidence about it --
REQUIRED to be a fit of that mechanism, checked against the fit's provenance,
because a reduction against someone else's fit of a different mechanism is not
a defensible operation and would produce a plausible child with no error
anywhere (the declaration's own words). The output is a model-spec: the LAST
child the gate accepted (`emitted_rung`). A ladder walks on only from an
accepted rung, so the rung it stops on may hold a candidate that was not
accepted; that candidate is recorded in its rung, with its verdict and its
whole document, and never displaces the model the walk had arrived at. When
the FIRST rung's best candidate is not accepted there is no accepted child,
and that candidate is minted with its verdict (`child_verdict` in
`reduce-report.json`): a worse-fitting reduction is still a result, and how
much was lost is the number a reader needs. Every candidate's cost is in the
report either way.

Refusals live at RUN time so that `--dry-run` computes an id for any
parameter value, which is what `tcat-conform` probes.

PARENT QUALITY (PI, 2026-10-11). A reduction is a
statement about a fit that is an optimum, so a parent whose fit is not one is
refused by name before any candidate is scored: any run with R2 below
`PARENT_R2_MIN`, or a first-order optimality above `PARENT_OPTIMALITY_MAX`.
Measured on a set of real PRBS runs cold-started from a multistart, one run
reached a NEGATIVE R2 and the ladder then accepted rungs relative to that non-fit.
The optimiser's `converged` flag is deliberately NOT the gate (a budget-capped
fit at an admissible trajectory is a fit; see `score.joint_verdict`); the
number is. A report that predates the fields is taken as it was, with a note.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from tcat_reduce import __version__  # noqa: E402
from tcat_tool.sdk.contract import RunContext, Tool, ToolError, entry_point
from tcat_tool.sdk.provenance import read_record
from tcat_kinetics import mechanism as mech_mod
from tcat_kinetics.integrate import NEWTON_ADMISSIBLE
from tcat_kinetics.thermo_model import spec_thermodynamics
from tcat_tool.sdk import short_name

from . import network, propose, score

#: This repository, stamped into every record this tool writes (not hashed:
#: the identity is the source digest; this says where that source lives).
SPOKE = "tcat-reduce"
METHOD = "limit-ladder"
REGISTRY = "reduction-methods"

#: A parent run fitting worse than this is not an optimum to take limits of
#: (on measured cold starts it refuses the run that did not fit and keeps the
#: weakest one that did).
PARENT_R2_MIN = 0.8
#: scipy's first-order optimality (scaled gradient infinity norm) at the parent's
#: optimum. A converged per-temperature parent sits below this, and a joint
#: parent within a decade of it, so a tighter floor would refuse a joint ladder
#: for a last-decade difference the gate is not about.
PARENT_OPTIMALITY_MAX = 1e-6


def _reduce_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--method", default=None,
                   help=f"reduction procedure from the hub's `{REGISTRY}` registry; required")
    p.add_argument("--target-parameters", type=int, default=None,
                   help="walk ACCEPTED rungs until the child has this many free constants; "
                        "absent means one step")
    p.add_argument("--step-tolerance", type=float, default=None,
                   help="geodesic tolerance; read by `mbam` only and refused otherwise")
    p.add_argument("--max-candidates", type=int, default=None,
                   help="how many proposed limits are refitted per rung, least sensitive first; "
                        f"absent means {propose.MAX_CANDIDATES}")


def _reduce_hashed(args, params: dict) -> dict:
    """The declaration's four hashed parameters, each only when given.

    `method` has no default -- two procedures reducing one parent are different
    claims -- so it is hashed when present and its absence is refused at run
    time, not here: a dry run must still compute an id. `target_parameters`
    bounds the answer. `step_tolerance` is declared hashed and is READ by the
    geodesic method alone; under `limit-ladder` a value would be hashed and
    ignored, which the hashed-parameter rule forbids, so the run refuses it.
    `max_candidates` decides which limits are tested, so it changes the answer;
    absent, the ladder refits `propose.MAX_CANDIDATES` per rung and the id is
    the one every reduction before contract 0.13.0 was minted under.
    """
    out = dict(params)
    if args.method is not None:
        out.setdefault("method", args.method)
    if args.target_parameters is not None:
        out.setdefault("target_parameters", args.target_parameters)
    if args.step_tolerance is not None:
        out.setdefault("step_tolerance", args.step_tolerance)
    if "target_parameters" in out:
        out["target_parameters"] = int(out["target_parameters"])
    if "step_tolerance" in out:
        out["step_tolerance"] = float(out["step_tolerance"])
    if args.max_candidates is not None:
        out.setdefault("max_candidates", args.max_candidates)
    if "max_candidates" in out:
        out["max_candidates"] = int(out["max_candidates"])
    return out


def _reduce_name(_args, inputs) -> str:
    stem = inputs[0].split("-20")[0] if inputs else "reduce"
    parts = [p for p in stem.split("-") if p not in ("spec",)]
    return short_name("-".join(parts)) if parts else "reduce"


def _read_spec(directory) -> dict:
    directory = Path(directory)
    for candidate in sorted(directory.glob("*.json")):
        if candidate.name == "provenance.json":
            continue
        document = json.loads(candidate.read_text(encoding="utf-8"))
        if "spec_id" in document and "family" in document:
            return document
    raise ToolError(
        f"input 0 ({directory.name}) is not a model specification; tcat-reduce takes the "
        "specification first and a fit of it second")


def _require_method(ctx: RunContext) -> str:
    from tcat_tool.declare import capability_values

    method = ctx.parameters.get("method")
    names = capability_values(REGISTRY)
    if method is None:
        raise ToolError(
            f"`method` is required (--param method=<name>); the `{REGISTRY}` registry holds "
            f"{names}, and this spoke implements {METHOD!r}")
    if method == "mbam":
        raise ToolError(
            "`mbam` is declared and not implemented here: it needs a geodesic on second "
            "derivatives this tree cannot yet certify (see the registry's blocked_on). This "
            f"spoke implements {METHOD!r}")
    if method != METHOD:
        raise ToolError(f"this spoke implements {METHOD!r}, not {method!r}; registry names: {names}")
    if "step_tolerance" in ctx.parameters:
        raise ToolError(
            "step_tolerance is a geodesic tolerance read by `mbam` alone; under "
            f"{METHOD!r} it would enter the id and change nothing: a hashed parameter must be read. Drop it.")
    cap = ctx.parameters.get("max_candidates")
    if cap is not None and (int(cap) != float(cap) or int(cap) < 1):
        raise ToolError(f"max_candidates must be a whole number of at least 1, not {cap!r}")
    return method


def _parent_quality(ctx: RunContext, label: str, r_squared, optimality) -> None:
    """Refuse a parent that is not an optimum (module docstring, PARENT QUALITY)."""
    advice = ("a reduction is a statement about a fit that is an optimum; refit the parent "
              "(seed it from a neighbouring temperature) before reducing")
    if r_squared is None:
        ctx.log(f"  {label}: the parent report carries no R2; the quality gate is not applied")
    elif not np.isfinite(r_squared) or r_squared < PARENT_R2_MIN:
        raise ToolError(
            f"the parent fit on {label} is not an optimum to reduce: R2 {r_squared:.4g} is below "
            f"{PARENT_R2_MIN:g}; {advice}")
    if optimality is None:
        ctx.log(f"  {label}: the parent report carries no first-order optimality; the quality "
                "gate is not applied")
    elif not np.isfinite(optimality) or optimality > PARENT_OPTIMALITY_MAX:
        raise ToolError(
            f"the parent fit on {label} did not converge: first-order optimality {optimality:.3g} "
            f"is above {PARENT_OPTIMALITY_MAX:g}; {advice}")


def _load_evidence(ctx: RunContext, parent_document: dict):
    """The fit artifact, checked to be a per-temperature fit OF input 0."""
    fit_dir = ctx.input_path(1)
    try:
        record = read_record(fit_dir)
    except FileNotFoundError as exc:
        raise ToolError(f"input 1 ({ctx.inputs[1]}) carries no provenance record") from exc
    named = record.get("inputs") or []
    if not named or named[0] != ctx.inputs[0]:
        raise ToolError(
            f"input 1 ({ctx.inputs[1]}) is not a fit of input 0: its provenance names "
            f"{named[0] if named else 'nothing'} at input 0, and a reduction is a statement "
            "about a mechanism and a dataset jointly. Reduce against a fit of this "
            "specification.")
    if not (fit_dir / "report.json").exists():
        raise ToolError(f"input 1 ({ctx.inputs[1]}) has no report.json; is it a fit artifact?")
    report = json.loads((fit_dir / "report.json").read_text(encoding="utf-8"))
    if "runs" not in report:
        # a JOINT fit: one geometry over the campaign; its Jacobian audit is the
        # certificate the per-run path reads per run
        if "parameters" not in report or "geometry" not in report:
            raise ToolError(f"input 1 ({ctx.inputs[1]}) is neither a per-temperature nor a joint fit report")
        if report.get("jacobian_source") in (None, "none"):
            raise ToolError(
                "the joint parent fit's Jacobian is unverifiable (jacobian_source 'none'), so its "
                "flat directions are not evidence; refit the parent anchored on a per-temperature "
                "fit of a nested mechanism.")
        # A joint report minted since 2026-09-29 carries the integrator's
        # certificate; one that does not predates it and is taken as it was.
        worst = report.get("newton_residual_max")
        if worst is not None and (not np.isfinite(worst) or worst > NEWTON_ADMISSIBLE):
            raise ToolError(
                f"the joint parent fit's trajectory is not a solution of the equations "
                f"(certificate {worst} against {NEWTON_ADMISSIBLE:g}); a limit of a "
                "non-solution is not a mechanism. Refit the parent first.")
        r2 = report.get("per_run_r_squared")
        _parent_quality(ctx, "the joint fit",
                        float(np.mean(r2)) if r2 else None, report.get("optimality"))
        return record, report, None
    for entry in report["runs"]:
        worst = entry.get("newton_residual_max")
        if worst is None or not np.isfinite(worst) or worst > NEWTON_ADMISSIBLE:
            raise ToolError(
                f"the parent fit's trajectory on {entry.get('label')} is not a solution of the "
                f"equations (certificate {worst} against {NEWTON_ADMISSIBLE:g}); a limit of a "
                "non-solution is not a mechanism. Refit the parent first.")
        if entry.get("jacobian_source") in (None, "none"):
            raise ToolError(
                f"the parent fit's Jacobian on {entry.get('label')} is unverifiable "
                "(jacobian_source 'none'), so its flat directions are not evidence. On this "
                "landscape that is the signature of a cold multistart landing off any basin "
                "(R2 below zero, every column refused): anchor the fit on the optimum of a "
                "mechanism it nests (`tcat-fit ... --in <nested fit>`) and reduce that.")
        _parent_quality(ctx, str(entry.get("label")), entry.get("r_squared"), entry.get("optimality"))
    ensemble = None
    if (fit_dir / "ensemble.json").exists():
        ensemble = json.loads((fit_dir / "ensemble.json").read_text(encoding="utf-8"))
    return record, report, ensemble


def _evidence_bounds(parent_document: dict, record: dict, report: dict, joint: bool):
    """Narrow the parent by the bounds its evidence fit was given at fit time.

    tcat-fit's joint paths read a hashed `bounds` (contract 0.11.0): a physical
    prior passed per fit, which may only narrow the specification's box. The
    evidence's optimum, its flat directions and every reachability verdict are
    statements about THAT box, so the parent the ladder reduces is the
    specification narrowed by it, and each child carries the image of the
    narrowed box (PI, 2026-12-16; the 2026-09-30 rule, bounds survive onto
    reduced parameters, applied to a fit-time prior). The minted child therefore
    declares the derived box, and its derivation says which bounds came from the
    fit, so a refit of the child cannot leave the region it was reduced in.

    Returns ``(document, applied)``; ``applied`` maps each name to
    ``{"specification": [lo, hi], "passed": [lo, hi]}`` as the fit reported it.
    """
    raw = (record.get("parameters") or {}).get("bounds")
    reported = report.get("bounds_passed") or {}
    if raw is None:
        if reported:
            raise ToolError(
                "the evidence fit's report carries bounds_passed but its provenance records no "
                "`bounds` parameter; the two disagree about what was fitted. Refit the parent.")
        return parent_document, {}
    if not joint:
        raise ToolError(
            "the evidence fit records `bounds`, which tcat-fit reads only on its joint paths; "
            "a per-temperature fit carrying it is not one this toolchain produced.")
    passed = json.loads(raw) if isinstance(raw, str) else dict(raw)
    if sorted(passed) != sorted(reported) or any(
            [float(v) for v in passed[n]] != [float(v) for v in reported[n]["passed"]] for n in passed):
        raise ToolError(
            f"the evidence fit's provenance records bounds {passed} but its report applied "
            f"{ {n: e.get('passed') for n, e in reported.items()} }; refit the parent.")
    from tcat_kinetics.thermo_model import build_from_spec

    model = build_from_spec(mech_mod.from_document(parent_document), ())
    names = list(model.names)
    document = json.loads(json.dumps(parent_document))
    declared = {p["name"]: p for p in document.setdefault("free_parameters", [])}
    applied = {}
    for name, (lo, hi) in passed.items():
        if name not in names:
            raise ToolError(f"the evidence fit's bounds name {name!r}, which is not a parameter "
                            f"of {parent_document.get('spec_id')}: {names}")
        j = names.index(name)
        spec_lo, spec_hi = float(model.lower[j]), float(model.upper[j])
        if float(lo) < spec_lo or float(hi) > spec_hi:
            raise ToolError(
                f"the evidence fit's bounds for {name!r} [{lo}, {hi}] reach outside "
                f"{parent_document.get('spec_id')}'s box [{spec_lo}, {spec_hi}] as this "
                "toolchain builds it; a passed bound only narrows.")
        entry = declared.get(name)
        if entry is None:
            entry = {"name": name, "description": f"{name}: box passed at fit time to the evidence fit"}
            document["free_parameters"].append(entry)
            declared[name] = entry
        entry["bounds"] = [float(lo), float(hi)]
        applied[name] = {"specification": [spec_lo, spec_hi], "passed": [float(lo), float(hi)]}
    if document["mechanism"].get("quasi_steady"):
        # a landscape input: its original parameters' box lives in extensions, and a
        # name passed to the fit is a landscape coordinate, carried by free_parameters
        inner = network.inner_bounds(document)
        if inner:
            document.setdefault("extensions", {})[network.INNER_BOUNDS_KEY] = inner
    return document, applied


#: The model-spec schema version the rewrites write against (network, qss).
CHILD_SCHEMA_VERSION = "0.6.0"


def _version_tuple(version: str) -> tuple:
    return tuple(int(p) for p in str(version).split(".")[:3])


def _reduce(ctx: RunContext) -> None:
    method = _require_method(ctx)
    parent_document = _read_spec(ctx.input_path(0))
    parent = mech_mod.from_document(parent_document)
    if mech_mod.spec_reactor(parent) is not None:
        raise ToolError(
            f"{parent.spec_id} asks for the axially-dispersed bed; this method scores "
            "candidates through the gradientless fitter, whose DAE path is where "
            "quasi-equilibrated steps are integrated today. The bed is a named follow-up.")
    joint = spec_thermodynamics(parent) is not None
    record, report, _ensemble = _load_evidence(ctx, parent_document)
    parent_document, bounds_applied = _evidence_bounds(parent_document, record, report, joint)
    if bounds_applied:
        parent = mech_mod.from_document(parent_document)
        ctx.log("parent narrowed by the evidence fit's passed bounds: " + ", ".join(
            f"{n} {a['passed']} (specification {a['specification']})"
            for n, a in bounds_applied.items()))
    if joint != ("runs" not in report):
        raise ToolError(
            f"{parent.spec_id} {'carries' if joint else 'has no'} thermodynamics block but the "
            f"evidence is a {'per-temperature' if joint else 'joint'} fit; a reduction is a "
            "statement about one parameterisation. Reduce against a fit of this specification.")
    try:
        runs, settings = score.rebuild_runs(ctx.store, record, parent)
    except score.EvidenceMismatch as exc:
        raise ToolError(str(exc)) from exc
    ctx.log(f"parent {parent.spec_id}: {len(parent.steps)} steps, "
            + (f"{len(parent_document.get('free_parameters', []))} physical parameters, joint"
               if joint else f"{parent.n_constants} free constants")
            + f"; evidence {ctx.inputs[1]} over {len(runs)} runs")
    try:
        evidence = (score.joint_evidence if joint else score.parent_evidence)(parent, runs, report, settings)
    except score.EvidenceMismatch as exc:
        raise ToolError(str(exc)) from exc
    ctx.log("parent residual reproduced; n_eff "
            + ", ".join(f"{n:.0f}" for n in evidence.n_eff))

    target = ctx.parameters.get("target_parameters")
    target = int(target) if target is not None else None
    cap = ctx.parameters.get("max_candidates")
    max_candidates = int(cap) if cap is not None else propose.MAX_CANDIDATES
    rungs = []
    document = parent_document
    stop_reason = "one step (no target_parameters)"
    while True:
        # Every move of the grammar, scored by the residual sensitivity of its own
        # limit direction at the parent's optimum (rotation-invariant over the
        # null space; the loadings reading is kept for the report only).
        candidates, ranking, unsupported = propose.candidates_from_evidence(
            document, evidence, report, max_candidates=max_candidates)
        ctx.log("move sensitivities (||J d||/||d||/sigma_1; proposed below "
                f"{propose.SENSITIVITY_CUT}): "
                + ", ".join(f"{r['move']}{tuple(r['steps'])}={r['sensitivity']:.3g}"
                            + ("*" if r["proposed"] else "") for r in ranking))
        if not candidates:
            if not rungs:
                raise ToolError(
                    "no move of this method applies to the specification, or none has a "
                    f"scorable direction; ranking: {json.dumps(ranking)[:600]}")
            stop_reason = "no move applies to the last accepted rung's child"
            break
        ctx.log(f"{len(candidates)} candidate(s): "
                + ", ".join(f"{c.move}{c.steps}" for c in candidates))
        rows, rewrites, kept = [], [], []
        for candidate in candidates:
            try:
                rewrites.append(network.apply(
                    document, candidate.move, candidate.steps,
                    parent_values=(dict(zip(evidence.parameter_names, map(float, evidence.theta)))
                                   if joint else None)))
                kept.append(candidate)
            except ValueError as exc:
                rows.append({"move": candidate.move, "steps": list(candidate.steps),
                             "proposed_from": candidate.proposed_from,
                             "verdict": "rewrite-refused", "message": str(exc)})
                ctx.log(f"  {candidate.move}{candidate.steps}: rewrite refused: {exc}")
        scored_all = score.score_candidates_parallel(rewrites, evidence, log=ctx.log)
        # REACHABILITY (PI, 2026-09-30): a limit the gate accepts must be reproduced
        # by the parent pushed along the limit to the edge of its physical box;
        # otherwise the child relies on a regime the parent's bounds exclude.
        def check_reachable(candidate, sc, probe=False):
            """Reachability, then the two verdicts it can turn into
            (PI 2026-10-12): a REACHABLE child that beats the parent beyond the gate's
            margin means the parent is not an optimum (`parent-not-optimal`; the
            campaign refits the parent from `reachability.parent_point`); and, for the
            joint WINNER (`probe`), an out-of-box optimum is checked against the
            child's in-box basin (`undetermined` when both pass)."""
            free, gain = (), None
            if joint and candidate.move == "vanish":
                # the entropy direction is free AND advances the limit: G = H - T S goes
                # up as S goes down, at the campaign's mean inverse temperature
                free = (network.joint_limit_directions(document, candidate.steps[0])[1],)
                t_ref = 1.0 / float(np.mean([1.0 / r.temperature_K for r in runs]))
                gain = (-t_ref / 1000.0,)
            direction = candidate.proposed_from.get("direction") or {}
            reach = score.reachability(sc, evidence, direction, free, gain)
            sc.reachability = reach
            ctx.log(f"  {candidate.move}{candidate.steps}: {reach['message']}")
            if reach["reachable"]:
                if score.parent_not_optimal(sc):
                    sc.verdict = "parent-not-optimal"
                    sc.message = (f"the child is reachable and fits better than the parent (ratio "
                                  f"{sc.ratio:.4f} < {1 - (sc.threshold - 1):.4f}): the parent is not an "
                                  "optimum. Refit it from reachability.parent_point before reducing.")
                    ctx.log(f"  {candidate.move}{candidate.steps}: {sc.message}")
                return
            sc.verdict, sc.message = "unreachable", reach["message"]
            if probe and joint and reach.get("infeasible"):
                pr = score.in_box_probe(sc, evidence, direction, free, gain)
                reach["in_box_probe"] = pr
                ib = pr.get("in_box") or {}
                ctx.log(f"  {candidate.move}{candidate.steps}: in-box probe -> {pr['verdict']} "
                        f"(in-box ratio {ib.get('ratio', float('nan')):.4f}, reachable "
                        f"{ib.get('reachable')}; out-of-box {pr['out_of_box_ratio']:.4f})")
                if pr["verdict"] == "undetermined":
                    sc.verdict = "undetermined"
                    sc.message = ("the child has an in-box fit that passes the gate and is reachable "
                                  f"(ratio {ib['ratio']:.4f}) and a better one outside the parent's box "
                                  f"(ratio {sc.ratio:.4f}); which one the ladder reports would be decided "
                                  "by where an optimiser stopped, so the rung stops here")

        candidate_of = {id(sc): c for c, sc in zip(kept, scored_all)}
        for candidate, sc in zip(kept, scored_all):
            if sc.verdict == "accepted":
                check_reachable(candidate, sc)
        scorable = [s for s in scored_all if np.isfinite(s.ratio)]
        if not scorable:
            # Every candidate was refused as a rewrite or failed its refit. The rung is
            # RECORDED -- each move with its verdict and the reason -- rather than left
            # on stderr: a ladder that stopped here must say what it tried and why
            # nothing could be scored.
            for candidate, scored in zip(kept, scored_all):
                rows.append(score.as_row(scored, evidence, proposed_from=candidate.proposed_from,
                                         direction_scan_result=None))
            reasons = "; ".join(f"{r['move']}{tuple(r['steps'])}: {r['verdict']}: "
                                f"{r.get('message') or 'no message'}" for r in rows)
            if not rungs:
                raise ToolError(f"no candidate could be refitted or written: {reasons}")
            rungs.append({"parent_spec_id": document["spec_id"], "candidates": rows,
                          "ranked_moves": ranking, "unsupported_limits": unsupported,
                          "chosen": {"move": None, "steps": [], "verdict": NO_SCORABLE_CANDIDATE,
                                     "ratio": None, "threshold": None, "reachability": None}})
            stop_reason = (f"no candidate of rung {len(rungs)} could be refitted or written "
                           f"({reasons})")
            break
        # Among candidates the GATE accepted, the one the data is most blind to
        # (the proposer's sensitivity), not the smallest ratio: between free
        # limits the ratio differences are the scoring optimiser's noise, and on
        # the joint ladder "smallest ratio" let an equilibration that blocks every
        # later species limit win on a fourth-decimal difference. No candidate
        # accepted: the best ratio, so the rejection recorded (and, on the first
        # rung, minted) is the closest one.
        sensitivity = {id(sc): c.proposed_from.get("sensitivity", float("inf"))
                       for c, sc in zip(kept, scored_all)}
        accepted = [sc for sc in scorable if sc.verdict == "accepted"]
        not_optimal = [sc for sc in scorable if sc.verdict == "parent-not-optimal"]
        # A parent that a reachable child beats is not an optimum, and every other
        # verdict of this rung is read against it: that candidate decides the rung.
        best = (min(not_optimal, key=lambda sc: sc.ratio) if not_optimal
                else min(accepted, key=lambda sc: propose.winner_key(
                    sc.rewrite.move, sensitivity[id(sc)], sc.ratio)) if accepted
                else min(scorable, key=lambda sc: sc.ratio))
        if joint:
            # Same rule as below, on the joint path: the scoring fits are
            # residual-only, so the
            # winner's geometry and intervals come from its guarded refit.
            try:
                winner = candidate_of[id(best)]
                best = score.refit_with_guards_joint(best, evidence)
                ctx.log(f"  winner {best.rewrite.move}{best.rewrite.steps} refitted jointly with "
                        f"guards: ratio {best.ratio:.4f} -> {best.verdict}")
                if best.verdict == "accepted":
                    # the guarded refit may reach a better optimum than the scoring
                    # fit, and a better one is exactly what may lie outside the box
                    check_reachable(winner, best, probe=True)
            except Exception as exc:                  # noqa: BLE001 -- recorded, never hidden
                best.verdict = "refit-inadmissible"
                best.message = (f"the guarded joint refit of the winner failed: "
                                f"{type(exc).__name__}: {str(exc)[:400]}")
                best.results = []
                ctx.log(f"  winner {best.rewrite.move}{best.rewrite.steps}: guarded joint refit "
                        f"failed -> {best.verdict}: {best.message[:200]}")
        if not joint:
            # The winner's intervals and geometry come from a GUARDED refit; the
            # scoring fits carry none, by design.
            # A guarded refit that cannot certify its trajectory (the fitter
            # REFUSES an inadmissible multistart) is a verdict on the candidate,
            # recorded (and on the first rung minted), never a crash -- met on a closure spec's
            # equilibrate move, whose derived K is so large that the DAE row
            # (K Pf - Pr)/(1 + K) goes degenerate.
            try:
                winner = candidate_of[id(best)]
                best = score.refit_with_guards(best, evidence)     # re-judges the verdict
                ctx.log(f"  winner {best.rewrite.move}{best.rewrite.steps} refitted with guards: "
                        f"ratio {best.ratio:.4f} -> {best.verdict}")
                if best.verdict == "accepted":
                    check_reachable(winner, best)
            except Exception as exc:                  # noqa: BLE001 -- recorded, never hidden
                best.verdict = "refit-inadmissible"
                best.message = (f"the guarded refit of the winner failed: {type(exc).__name__}: "
                                f"{str(exc)[:400]}")
                best.results = []
                ctx.log(f"  winner {best.rewrite.move}{best.rewrite.steps}: guarded refit failed -> "
                        f"{best.verdict}: {best.message[:200]}")
        for candidate, scored in zip(kept, scored_all):
            scan = None
            if not joint:
                # the 1-D RSS scan along the MOVE's direction, for the reader
                scan = score.direction_scan(evidence, candidate.proposed_from["direction"])
            rows.append(score.as_row(scored, evidence, proposed_from=candidate.proposed_from,
                                     direction_scan_result=scan))
        rungs.append({"parent_spec_id": document["spec_id"], "candidates": rows,
                      "ranked_moves": ranking,
                      "unsupported_limits": unsupported,
                      "chosen": {"move": best.rewrite.move, "steps": list(best.rewrite.steps),
                                 "verdict": best.verdict, "ratio": best.ratio,
                                 "threshold": best.threshold,
                                 # parent-not-optimal: `parent_point` is where the parent is
                                 # refitted from; undetermined: `in_box_probe` holds both fits
                                 "reachability": dict(best.reachability)
                                 if best.reachability else None},
                      "child_document": best.rewrite.document})
        document = best.rewrite.document
        child = best.child
        if target is None:
            break
        if best.verdict != "accepted":
            stop_reason = f"the best candidate of rung {len(rungs)} was {best.verdict}"
            break
        if child.n_constants <= target:
            stop_reason = f"reached {child.n_constants} free constants (target {target})"
            break
        # The next rung's evidence is this rung's refit: its FitResults carry
        # the geometry the proposer reads, and its residual is the new parent's.
        if joint:
            evidence = score.evidence_from_joint_result(child, runs, best.results[0], settings)
            report = score.joint_report(best.results[0], evidence.model)
        else:
            evidence = score.evidence_from_results(child, runs, best.results, settings)
            report = {"runs": [r.as_dict() for r in best.results]}
    emitted = emitted_rung(rungs)
    final = rungs[emitted]
    child_document = emitted_child_document(rungs, emitted, ctx.inputs[0], ctx.artifact_id)
    if bounds_applied:
        child_document["derivation"] += (
            "; boxes derived from the evidence fit's passed bounds "
            + ", ".join(f"{n} {a['passed']}" for n, a in bounds_applied.items()))

    from tcat_data import validate_model_spec

    # The rewrites write fields (`quasi_steady`, `modified`, structured rate laws)
    # that exist from schema CHILD_SCHEMA_VERSION on, so a child declares at least
    # that version, whatever its parent declared. Found 2026-09-30: the TST
    # example was still on 0.1.0 and its every species-limit child failed
    # validation on fields the schema it named did not have.
    if _version_tuple(child_document.get("schema_version", "0.0.0")) < _version_tuple(CHILD_SCHEMA_VERSION):
        child_document["schema_version"] = CHILD_SCHEMA_VERSION
    check = validate_model_spec(child_document)
    if not check.ok:
        raise ToolError(f"the reduced specification is not valid:\n{check.render()}")
    parsed = mech_mod.from_document(child_document)
    verified = mech_mod.validate_with_discopt(parsed, [1.0] * parsed.n_constants, 500.0)
    if not verified["ok"]:
        raise ToolError("discopt-mkm rejects the reduced mechanism (element or site balance): "
                        + "; ".join(verified["errors"]))
    ctx.log(f"child {parsed.spec_id}: {len(parsed.steps)} steps, {parsed.n_constants} free "
            f"constants; verdict {final['chosen']['verdict']} (ratio {final['chosen']['ratio']:.4f} "
            f"vs {final['chosen']['threshold']:.4f}); rung {emitted + 1} of {len(rungs)}")
    if emitted < len(rungs) - 1:
        last = rungs[-1]["chosen"]
        if last["move"] is None:
            ctx.log(f"rung {len(rungs)}: {stop_reason}; recorded in its rung, nothing emitted")
        else:
            ctx.log(f"rung {len(rungs)}'s best candidate, {last['move']}{tuple(last['steps'])}, "
                    f"was {last['verdict']}: recorded in its rung, not emitted")

    (ctx.workdir / "model-spec.json").write_text(
        json.dumps(child_document, indent=2) + "\n", encoding="utf-8")
    payload = {
        "method": method,
        "parameterisation": "joint" if joint else "per-temperature",
        "parent_spec_id": parent.spec_id,
        "parent_artifact": ctx.inputs[0],
        "evidence_artifact": ctx.inputs[1],
        "settings": settings,
        **({"bounds_passed": bounds_applied} if bounds_applied else {}),
        "level": score.LEVEL,
        "score_multistart": score.SCORE_MULTISTART,
        "max_candidates": max_candidates,
        "target_parameters": target,
        "stop_reason": stop_reason,
        "rungs": rungs,
        # The emitted model-spec: the last ACCEPTED child, or the first rung's
        # candidate with its verdict when the gate accepted nothing.
        "child_spec_id": child_document["spec_id"],
        "child_n_free_constants": parsed.n_constants,
        "child_verdict": final["chosen"]["verdict"],
        "child_rung": emitted + 1,
        "accepted_rungs": sum(1 for r in rungs if r["chosen"]["verdict"] == "accepted"),
        "derivation": child_document["derivation"],
    }
    (ctx.workdir / "reduce-report.json").write_text(
        json.dumps(payload, indent=2, default=score._jsonable) + "\n", encoding="utf-8")
    seed = parent_seed_document(rungs, runs, ctx.inputs[0])
    if seed is not None:
        (ctx.workdir / PARENT_SEED_FILE).write_text(
            json.dumps(seed, indent=2) + "\n", encoding="utf-8")
        ctx.log(f"the parent is not an optimum: {PARENT_SEED_FILE} carries the point to refit "
                f"{seed['seed_of']} from (pass this artifact to tcat-fit as its parent seed)")


#: The verdict of a rung on which every candidate was refused as a rewrite or failed
#: its refit: recorded with each candidate's own verdict and reason, never emitted.
NO_SCORABLE_CANDIDATE = "no-scorable-candidate"


def emitted_rung(rungs: list) -> int:
    """Index of the rung whose chosen child is the model-spec this run emits.

    The last rung the gate ACCEPTED. The ladder takes a further rung only from
    an accepted one, so a rung that was not accepted is always the one it stops
    on, and until 2026-11-11 that rung's candidate was what the artifact
    carried: a ladder that accepted a limit and then met a rejection emitted
    the REJECTED child as `model-spec.json` and named it at the top of the
    report, beside a `stop_reason` saying it had been rejected. A reader who
    refitted the artifact was fitting a model the gate had refused.

    With no accepted rung there is no accepted child: the answer is the first
    rung, whose best candidate is minted with its verdict, as the declaration
    asks (a reduction that fits worse than its parent is still a result).
    """
    accepted = [i for i, rung in enumerate(rungs) if rung["chosen"]["verdict"] == "accepted"]
    return accepted[-1] if accepted else 0


def emitted_child_document(rungs: list, index: int, input_artifact: str, artifact_id: str) -> dict:
    """The model-spec of rung `index`, described relative to the tool's INPUT.

    `derived_from` names the input specification, so the lineage an anchored
    refit reads and the derivation a reader follows are composed over the rungs
    walked to reach this child -- and over no rung after it
    (network.compose_lineage: each rewrite records its constants against its
    immediate parent only).
    """
    walked = rungs[:index + 1]
    document = dict(walked[-1]["child_document"])
    document["derived_from"] = f"art://{input_artifact}"
    document["extensions"] = dict(document.get("extensions") or {})
    document["extensions"]["parameter_lineage"] = network.compose_lineage(
        [r["child_document"] for r in walked])
    document["derivation"] = "; then ".join(
        r["candidates"][_chosen_index(r)]["derivation"] for r in walked)
    document["provenance"] = artifact_id
    document["extensions"]["artifact_id"] = artifact_id
    return document


#: Written beside reduce-report.json when the ladder stops `parent-not-optimal`.
PARENT_SEED_FILE = "parent-seed.json"


def parent_seed_document(rungs: list, runs: list, input_spec_artifact: str) -> dict | None:
    """The point to refit a non-optimal parent from, as tcat-fit reads an anchor.

    Contract 0.8.0 (PI, 2026-10-12): a rung stops
    `parent-not-optimal` when a reachable child fits better than the parent, and
    `reachability.parent_point` is the parent pushed along the limit to the edge
    of its box. tcat-fit takes this artifact as its `parent_seed` input, so the
    refit's provenance cites the rung that found the point. The document has the
    SHAPE of a fit report's anchor, so tcat-fit reads it with the anchor's own
    code: joint, `parameters`/`theta` in the parent's coordinates; per
    temperature, `runs[]` with `temperature_K`, `constants`, `log10_k` and
    `log10_scale`. `seed_of` is the parent's spec_id; `seed_of_artifact` its
    artifact id when the rung's parent is this tool's input (rung 1). None for
    any other verdict.
    """
    if not rungs:
        return None
    final = rungs[-1]
    chosen = final.get("chosen") or {}
    point = (chosen.get("reachability") or {}).get("parent_point")
    if chosen.get("verdict") != "parent-not-optimal" or not point:
        return None
    doc = {"kind": "parent-seed", "seed_of": final["parent_spec_id"],
           "from_rung": len(rungs), "move": chosen.get("move"), "steps": chosen.get("steps"),
           "child_ratio": chosen.get("ratio"), "threshold": chosen.get("threshold")}
    if len(rungs) == 1:
        doc["seed_of_artifact"] = input_spec_artifact
    if isinstance(point, dict):                                   # joint
        doc["parameters"] = list(point["parameters"])
        doc["theta"] = [float(v) for v in point["values"]]
        return doc
    temperature = {r.label: float(r.temperature_K) for r in runs}
    doc["runs"] = []
    for entry in point:
        names, values = list(entry["parameters"]), [float(v) for v in entry["values"]]
        if names[-1] != "log10_scale":
            raise ValueError(f"a per-temperature parent point ends in {names[-1]!r}, not log10_scale")
        doc["runs"].append({"label": entry["run"], "temperature_K": temperature[entry["run"]],
                            "constants": names[:-1], "log10_k": values[:-1],
                            "log10_scale": values[-1]})
    return doc


def _chosen_index(rung: dict) -> int:
    chosen = rung["chosen"]
    for k, row in enumerate(rung["candidates"]):
        if row.get("move") == chosen["move"] and row.get("steps") == chosen["steps"] \
                and "derivation" in row:
            return k
    raise RuntimeError("the chosen candidate is not among the rung's rows")


REDUCE = Tool(
    spoke=SPOKE,
    version=__version__,
    libraries=("tcat_kinetics", "tcat_fit"),
    name="tcat-reduce",
    prefix="red",
    help="Reduce a mechanism to the parameters its data can support; emits a model-spec.",
    epilog=("The child is a LIMIT of the parent -- a step quasi-equilibrated, an\n"
            "intermediate quasi-steady (merged, lumped, or Briggs-Haldane) -- chosen\n"
            "from the fit's flat directions, refitted warm, and gated by the F-form\n"
            "likelihood ratio at the effective sample size. Nothing is made\n"
            "irreversible: that limit breaks the cycle constraint."),
    run=_reduce,
    min_inputs=2,
    max_inputs=2,
    add_arguments=_reduce_arguments,
    hashed_parameters=_reduce_hashed,
    # The declaration's three parameters; any other --param key is refused by name.
    known_parameters="declaration",
    artifact_name=_reduce_name,
    default_durability="durable",
    notes="tcat-reduce. Prototype of the limit-ladder method on the gradientless path.",
)

reduce_main = entry_point(REDUCE)
