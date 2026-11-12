"""What each candidate costs on the same data, and whether the gate accepts it.

A reduction is a statement about a model AND a dataset jointly, so the tool
rebuilds the fit's runs from the fit's own provenance (the data artifacts and
the hashed settings it was minted under), recomputes the parent's residual at
its recorded optimum and REFUSES if that does not reproduce the reported value
-- two guards, and a disagreement means this toolchain cannot reproduce the
evidence it is being asked to reduce against, which is not a warning.

Each candidate is refitted from the embedding point (`Rewrite.warm_start`: the
child at the parent's optimum, where it reproduces the parent's residual in the
limit) plus a few random starts, through `tcat_fit.fit.fit_campaign` -- the
fitter's own protocol, anchor first with the scale free, then the others with
it held. The verdict is the F-form likelihood-ratio gate at the EFFECTIVE
sample size (`tcat_fit.threshold`): accepted when

    sum(RSS_child) / sum(RSS_parent) <= 1 + d F(d, dof) / dof,
    d = n_runs * n_removed, dof = sum(n_eff) - (n_runs * p_parent + 1),

which is the profile-likelihood boundary generalised to d removed parameters.
Pooling per-temperature fits under one gate treats them as one model, which
they are not quite; the per-run ratios are carried so a reader can disagree.

`LEVEL` and `SCORE_MULTISTART` are constants of the `limit-ladder` method: a
different level or budget is a different procedure, and would be a different
registry name.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from tcat_kinetics import data as _data
from tcat_kinetics import mechanism as mech_mod
from tcat_kinetics.integrate import NEWTON_ADMISSIBLE
from tcat_fit import fit as _fit
from tcat_fit.parallel import sum_of_squares
from tcat_fit import threshold as _threshold

from .network import Rewrite

LEVEL = 0.95
#: Evaluations per scoring fit. A candidate starts at the embedding point, where
#: the child already reproduces the parent's residual in the limit, so the
#: refit is a local polish; the parent's own budget (300-600) is for cold starts.
SCORE_MAX_NFEV = 150
#: The joint scoring budget. A joint candidate starts at the embedding point
#: by lineage (`joint.warm_start_from_parent`) and a joint residual is three
#: integrations; measured at minutes per candidate WITH the guards at 150. The
#: PI's instruction (2026-09-28): residual only, ~50 evaluations; the winner is
#: refitted with the guards on (`refit_with_guards_joint`).
SCORE_MAX_NFEV_JOINT = 50
#: Candidates are refitted in separate processes -- JAX on CPU leaves most cores
#: idle on these small solves, and the candidates are independent.
SCORE_WORKERS = 4
#: Random starts beside the embedding seed. ONE, measured: a start costs tens
#: of seconds per run on real data and a candidate carries the fitter's full
#: post-fit guards, so three random starts put a rung at an hour; the seed is
#: the start that means something (the child at the parent's optimum) and the
#: random one is the guard against its basin.
SCORE_MULTISTART = 1
#: The recomputed parent RSS must agree with the reported one to this relative
#: tolerance. The reported value was computed by the same integrator at the same
#: point; anything beyond rounding means a different toolchain minted the fit.
RSS_AGREEMENT_RTOL = 1e-6
SCAN_DECADES = (-2.0, -1.0, 1.0, 2.0)


class EvidenceMismatch(ValueError):
    """The fit's evidence does not reproduce under this toolchain."""


@dataclass
class ParentEvidence:
    mech: object
    runs: list
    settings: dict
    log10: list[dict[str, float]]          # per run, by constant name
    log10_scale: list[float]
    rss_reported: list[float]
    rss_recomputed: list[float]
    n_eff: list[float]
    residual_fns: list = field(default_factory=list, repr=False)

    @property
    def rss_total(self) -> float:
        return math.fsum(self.rss_recomputed)

    @property
    def n_parameters(self) -> int:
        """The per-temperature model's count: constants per run plus one shared scale."""
        return len(self.runs) * self.mech.n_constants + 1

    def vector(self, i: int, names=None) -> np.ndarray:
        names = list(names or self.mech.constant_names)
        return np.asarray([self.log10[i][n] for n in names] + [self.log10_scale[i]])

    @property
    def parameter_names(self) -> list[str]:
        """The per-run parameter space a move's direction is written in."""
        return list(self.mech.constant_names) + ["log10_scale"]

    def jacobians(self) -> list[np.ndarray]:
        """The AD Jacobian of each run's residual at the recorded optimum,
        (n_meas, n_constants + 1). One forward pass per run; cached."""
        if not hasattr(self, "_jacobians"):
            import jax
            import jax.numpy as jnp

            out = []
            for i, run in enumerate(self.runs):
                _predict, residual, _newton = _data._make_residual(
                    self.mech, run, censoring=self.settings.get("censoring", "ignore"),
                    solver=self.settings.get("solver"))
                out.append(np.asarray(jax.jacfwd(residual)(jnp.asarray(self.vector(i)))))
            self._jacobians = out
        return self._jacobians


def rebuild_runs(store, record: dict, mech, *, observed_species: str = "CO2") -> tuple[list, dict]:
    """The fit's runs, from the artifacts and settings its provenance names.

    Inputs are sorted by the one classifier every tool shares
    (`tcat_kinetics.data.classify_fit_inputs`): after the specification, a fit
    anchor, a reduction rung's parent seed, or a seed the store lacks (a seed is
    recorded, not needed) is skipped as the fitter skipped it; everything else is
    data, and missing data is refused by name.
    """
    from pathlib import Path

    settings = dict(record.get("parameters", {}))
    dt = float(settings.get("dt", 0.05))
    try:
        sorted_inputs = _data.classify_fit_inputs(store, record)
    except _data.FitInputsError as exc:
        raise EvidenceMismatch(str(exc)) from None
    runs = []
    for artifact_id in sorted_inputs.data:
        directory = Path(store.get(artifact_id))
        document = _data.read_dataset_document(directory)
        table = _data.read_table(directory)
        runs.append(_data.run_from(mech, document, table, dt, observed_species))
    if settings.get("start_time") is not None or settings.get("end_time") is not None:
        # the same window the fitter applied, or the parent's residual is recomputed on
        # different data and the evidence check fails for a reason that is not the fit
        runs = [_data.window(r, settings.get("start_time"), settings.get("end_time")) for r in runs]
    return runs, settings


def _plain_residual(mech, run, settings):
    predict, _residual, _newton = _data._make_residual(
        mech, run, censoring=settings.get("censoring", "ignore"), solver=settings.get("solver"))

    def plain(vector):
        return np.asarray(predict(np.asarray(vector, dtype=float))) - run.observed

    return plain


def parent_evidence(mech, runs: list, report: dict, settings: dict) -> ParentEvidence:
    """Recompute the parent at its recorded optimum and hold it to the report."""
    entries = report["runs"]
    if len(entries) != len(runs):
        raise EvidenceMismatch(
            f"the report carries {len(entries)} runs and the provenance rebuilt {len(runs)}")
    log10, scales, reported, recomputed, n_eff, fns = [], [], [], [], [], []
    for entry, run in zip(entries, runs):
        if entry.get("label") != run.label:
            raise EvidenceMismatch(
                f"report run {entry.get('label')!r} does not match rebuilt run {run.label!r}")
        by_name = dict(zip(entry["constants"], entry["log10_k"]))
        missing = [n for n in mech.constant_names if n not in by_name]
        if missing:
            raise EvidenceMismatch(f"the report has no value for {missing} on {run.label}")
        plain = _plain_residual(mech, run, settings)
        vector = [by_name[n] for n in mech.constant_names] + [float(entry["log10_scale"])]
        residual = plain(vector)
        rss = sum_of_squares(residual)
        want = float(entry["residual_sum_of_squares"])
        if not np.isclose(rss, want, rtol=RSS_AGREEMENT_RTOL, atol=0.0):
            raise EvidenceMismatch(
                f"{run.label}: the parent's residual at its recorded optimum recomputes to "
                f"{rss:.10g} against the reported {want:.10g}; this toolchain does not "
                "reproduce the fit it is asked to reduce against. Refit the parent under the "
                "installed tools and reduce against that.")
        log10.append(by_name)
        scales.append(float(entry["log10_scale"]))
        reported.append(want)
        recomputed.append(rss)
        n_eff.append(_threshold.effective_n([residual]))
        fns.append(plain)
    return ParentEvidence(mech=mech, runs=runs, settings=settings, log10=log10,
                          log10_scale=scales, rss_reported=reported, rss_recomputed=recomputed,
                          n_eff=n_eff, residual_fns=fns)


def evidence_from_results(mech, runs: list, results: list, settings: dict) -> ParentEvidence:
    """A rung's refit as the evidence for the NEXT rung (the in-run ladder)."""
    log10, scales, rss, n_eff, fns = [], [], [], [], []
    for run, result in zip(runs, results):
        plain = _plain_residual(mech, run, settings)
        vector = np.concatenate([result.log10_k, [result.log10_scale]])
        residual = plain(vector)
        log10.append(dict(zip(mech.constant_names, map(float, result.log10_k))))
        scales.append(float(result.log10_scale))
        rss.append(sum_of_squares(residual))
        n_eff.append(_threshold.effective_n([residual]))
        fns.append(plain)
    return ParentEvidence(mech=mech, runs=runs, settings=settings, log10=log10,
                          log10_scale=scales, rss_reported=list(rss), rss_recomputed=rss,
                          n_eff=n_eff, residual_fns=fns)


# ------------------------------------------------------------------ joint fits

@dataclass
class JointEvidence:
    """A JOINT (thermodynamically consistent) fit as the parent: one parameter
    vector over every run, physical names. Same duties as `ParentEvidence`
    (reproduce the optimum, hold it to the report, carry n_eff per run), a
    different parameter space -- the reduction removes (prefactor, barrier) and
    (dH, dS) PAIRS, and an equilibrated step costs nothing but its pair."""
    mech: object
    runs: list
    settings: dict
    model: object
    theta: np.ndarray
    rss_reported: list[float]
    rss_recomputed: list[float]
    n_eff: list[float]
    kind: str = "joint"

    @property
    def rss_total(self) -> float:
        return math.fsum(self.rss_recomputed)

    @property
    def n_parameters(self) -> int:
        return int(self.model.n_params)

    @property
    def parameter_names(self) -> list[str]:
        return list(self.model.names)

    def jacobians(self) -> list[np.ndarray]:
        """The AD Jacobian of the stacked joint residual at theta, as ONE block."""
        if not hasattr(self, "_jacobians"):
            import jax
            import jax.numpy as jnp

            fn = joint_residual_fn(self.model)
            self._jacobians = [np.asarray(jax.jacfwd(fn)(jnp.asarray(self.theta)))]
        return self._jacobians

    @property
    def log10(self) -> list[dict[str, float]]:
        """The parent's RATE CONSTANTS at each run temperature, by name -- what
        `Rewrite.warm_start` and the report read; derived slots included."""
        names = tuple(self.mech.constant_names) + tuple(self.mech.derived_names)
        out = []
        for r, run in enumerate(self.runs):
            k = np.asarray(self.model.log10_constants(
                np.asarray(self.theta), run.temperature_K, self.model.gas_terms[r]))
            out.append(dict(zip(names, map(float, k))))
        return out

    @property
    def log10_scale(self) -> list[float]:
        return [float(self.theta[-1])] * len(self.runs)


def joint_residual_fn(model):
    """The stacked joint residual as one JAX function of theta -- the
    computation `tcat_fit.joint.fit_joint` minimises. Differentiable, so the
    proposer's Jacobian is one forward pass over it."""
    import jax.numpy as jnp
    from tcat_kinetics import integrate as _int
    from tcat_fit.joint import at_observed

    _integrate, production = model.integrator()
    clean = _int.clean_surface(model.mech)
    _, _, _, _, iscale = model.slices()
    ys = [jnp.asarray(run.y) for run in model.runs]
    obs = [jnp.asarray(run.observed) for run in model.runs]

    def residual(theta):
        theta = jnp.asarray(theta)
        scale = 10.0 ** theta[iscale]
        parts = []
        for i, run in enumerate(model.runs):
            k = 10.0 ** model.log10_constants(theta, run.temperature_K, model.gas_terms[i])
            parts.append(at_observed(run, scale * production(k, ys[i], run.dt, clean, "CO2")) - obs[i])
        return jnp.concatenate(parts)

    return residual


def joint_residuals(model, theta) -> list[np.ndarray]:
    """Per-run plain residuals of a joint model at `theta`, split by run."""
    stacked = np.asarray(joint_residual_fn(model)(np.asarray(theta, dtype=float)))
    out, pos = [], 0
    for run in model.runs:
        m = len(run.observed)
        out.append(stacked[pos:pos + m])
        pos += m
    return out


def joint_evidence(mech, runs: list, report: dict, settings: dict) -> JointEvidence:
    """Recompute the joint parent at its recorded optimum and hold it to the report."""
    from tcat_kinetics.thermo_model import build_from_spec

    model = build_from_spec(mech, runs, solver=settings.get("solver"))
    if list(model.names) != list(report.get("parameters", [])):
        raise EvidenceMismatch(
            f"the joint report's parameters {report.get('parameters')} are not the model this "
            f"toolchain builds for {mech.spec_id}: {list(model.names)}")
    theta = np.asarray(report["theta"], dtype=float)
    residuals = joint_residuals(model, theta)
    recomputed = [sum_of_squares(r) for r in residuals]
    want = float(report["rss"])
    if not np.isclose(math.fsum(recomputed), want, rtol=RSS_AGREEMENT_RTOL, atol=0.0):
        raise EvidenceMismatch(
            f"the joint parent's residual at its recorded optimum recomputes to {math.fsum(recomputed):.10g} "
            f"against the reported {want:.10g}; this toolchain does not reproduce the fit it is "
            "asked to reduce against. Refit the parent under the installed tools and reduce against that.")
    n_eff = [_threshold.effective_n([r]) for r in residuals]
    return JointEvidence(mech=mech, runs=runs, settings=settings, model=model, theta=theta,
                         rss_reported=[want], rss_recomputed=recomputed, n_eff=n_eff)


def joint_report(result, model) -> dict:
    """A joint FitResult as the report the proposer reads on the next rung."""
    return {"parameters": list(model.names), "theta": [float(v) for v in result.theta],
            "rss": float(result.rss), "geometry": dict(result.geometry or {}),
            "jacobian_source": result.jacobian_source,
            "per_run_r_squared": [float(v) for v in result.per_run_r2]}


def joint_verdict(rss: float, certificate, ratio: float, threshold: float) -> tuple[str, str]:
    """The gate on a joint refit, in one place so a test can read it.

    Certificate first (an unconverged trajectory is not evidence),
    then the F-form ratio. The optimiser's own `converged` flag is NOT a gate,
    exactly as on the per-temperature path: a budget-capped fit at an
    admissible trajectory is a fit, and until 2026-09-29 this rule read
    `not converged and ratio > 1`, which Python parses as `A or (B and C)` and
    let an unconverged child through whenever its ratio was below one."""
    if not np.isfinite(rss):
        return "refit-inadmissible", "the joint refit's residual is not finite"
    if certificate is None or not np.isfinite(certificate) or certificate > NEWTON_ADMISSIBLE:
        return ("refit-inadmissible",
                f"the joint refit's trajectory is not a solution of the equations "
                f"(certificate {certificate} against {NEWTON_ADMISSIBLE:g})")
    if ratio <= threshold:
        return "accepted", ""
    return "rejected", ""


def score_candidate_joint(rewrite: Rewrite, evidence: JointEvidence, *, level: float = LEVEL,
                          multistart: int = SCORE_MULTISTART, log=None) -> ScoredCandidate:
    """Refit the child JOINTLY, warm from the parent's joint optimum, and gate it.

    Residual only (`guards=False`), like the per-temperature scorer: the
    winner is refitted with the guards on by `refit_with_guards_joint`. The
    gate is the same as the per-temperature one -- the integrator's certificate
    first (an unconverged trajectory is not evidence), then the
    F-form threshold. Until 2026-09-29 the joint path checked no certificate,
    and its verdict line read `not converged and ratio > 1`, which Python
    parses as `A or (B and C)`: an unconverged child with a ratio below one
    went on to the gate and could be accepted.
    """
    from tcat_kinetics.thermo_model import build_from_spec
    from tcat_fit import joint as _joint

    child = mech_mod.from_document(rewrite.document)
    scored = ScoredCandidate(rewrite=rewrite, level=level, multistart=multistart)
    scored.n_eff_total = float(sum(evidence.n_eff))
    try:
        child_model = build_from_spec(child, evidence.runs, solver=evidence.settings.get("solver"))
        scored.n_removed = int(evidence.model.n_params - child_model.n_params)
        scored.dof = max(scored.n_eff_total - evidence.n_parameters, 1.0)
        scored.threshold = _threshold.f_form_threshold(
            scored.n_eff_total, evidence.n_parameters, n_removed=max(scored.n_removed, 1), level=level)
        x0 = _joint.warm_start_from_parent(child_model, evidence.model, evidence.theta)
        scored.warm_start = [dict(zip(child_model.names, map(float, x0)))]
        result = _joint.fit_joint(child_model, x0, n_multistart=multistart,
                                  max_nfev=min(int(evidence.settings.get("max_nfev", 600)),
                                               SCORE_MAX_NFEV_JOINT),
                                  seed_label=f"{child.spec_id}:reduce", guards=False,
                                  pins=joint_scale_pins(evidence.settings, evidence.runs))
    except Exception as exc:                          # noqa: BLE001 -- recorded, never hidden
        # the joint fitter refuses non-solutions by raising, which is a
        # verdict on the candidate, not a failure of the machinery
        scored.verdict = "refit-inadmissible" if "INADMISSIBLE" in str(exc) else "refit-failed"
        scored.message = f"{type(exc).__name__}: {exc}"
        if log:
            log(f"  {rewrite.move}{rewrite.steps}: joint refit {scored.verdict}: {scored.message}")
        return scored
    scored.results = [result]
    scored.log10_scale = float(result.theta[-1])
    scored.rss_child = [sum_of_squares(r) for r in joint_residuals(child_model, result.theta)]
    scored.ratio = math.fsum(scored.rss_child) / evidence.rss_total
    scored.verdict, scored.message = joint_verdict(
        result.rss, result.newton_residual_max, scored.ratio, scored.threshold)
    if scored.message:
        scored.message += f"; {result.message}"
    if log:
        log(f"  {rewrite.move}{rewrite.steps}: joint ratio {scored.ratio:.4f} vs threshold "
            f"{scored.threshold:.4f} -> {scored.verdict} (child {child_model.n_params} parameters)")
    return scored


def refit_with_guards_joint(scored: ScoredCandidate, evidence: JointEvidence, *,
                            multistart: int = SCORE_MULTISTART) -> ScoredCandidate:
    """The joint winner's guarded refit: the geometry the next rung's proposer
    reads and the report's intervals.

    ONE descent from the same warm start the scoring used (the embedding point,
    `joint.warm_start_from_parent`), at the full budget with the guards on --
    never a second `least_squares` restarted from the scoring fit's end point.
    That restart once decided a rung by platform: from the identical scored
    point, arm64 moved a short way along a flat direction and stayed in the
    box, x86 walked an order of magnitude further into a better basin outside
    it; a single full-budget descent from the warm start gave the same answer on
    both.
    (`fit_joint`'s own restart-at-winner rounds do not run on these models: they
    carry linear constraints, and the rounds are skipped there.)"""
    from tcat_kinetics.thermo_model import build_from_spec
    from tcat_fit import joint as _joint

    child = mech_mod.from_document(scored.rewrite.document)
    child_model = build_from_spec(child, evidence.runs, solver=evidence.settings.get("solver"))
    x0 = (np.asarray([scored.warm_start[0][n] for n in child_model.names], dtype=float)
          if scored.warm_start else
          _joint.warm_start_from_parent(child_model, evidence.model, evidence.theta))
    result = _joint.fit_joint(child_model, x0,
                              n_multistart=multistart,
                              max_nfev=int(evidence.settings.get("max_nfev", 600)),
                              seed_label=f"{child.spec_id}:reduce:guarded", guards=True,
                              pins=joint_scale_pins(evidence.settings, evidence.runs))
    scored.results = [result]
    scored.log10_scale = float(result.theta[-1])
    scored.rss_child = [sum_of_squares(r) for r in joint_residuals(child_model, result.theta)]
    scored.ratio = math.fsum(scored.rss_child) / evidence.rss_total
    scored.verdict, scored.message = joint_verdict(
        result.rss, result.newton_residual_max, scored.ratio, scored.threshold)
    return scored


def evidence_from_joint_result(child, runs: list, result, settings: dict) -> JointEvidence:
    """A rung's joint refit as the evidence for the NEXT rung."""
    from tcat_kinetics.thermo_model import build_from_spec

    model = build_from_spec(child, runs, solver=settings.get("solver"))
    residuals = joint_residuals(model, result.theta)
    rss = [sum_of_squares(r) for r in residuals]
    return JointEvidence(mech=child, runs=runs, settings=settings, model=model,
                         theta=np.asarray(result.theta, dtype=float), rss_reported=[float(result.rss)],
                         rss_recomputed=rss, n_eff=[_threshold.effective_n([r]) for r in residuals])


def direction_scan(evidence: ParentEvidence, loadings: dict[str, float]) -> dict:
    """RSS ratio at +/-1 and +/-2 decades along a flat direction, per run.

    Four integrations per run. The sign of a flat direction is arbitrary, so
    the scan is what tells a reader whether the data is indifferent both ways
    (a genuine ridge) or wanted the limit we cannot take.
    """
    names = list(evidence.mech.constant_names)
    v = np.zeros(len(names) + 1)
    for name, w in loadings.items():
        bare = name[6:] if name.startswith("log10_") else name
        if bare in names:
            v[names.index(bare)] = float(w)
    norm = float(np.linalg.norm(v))
    if norm == 0.0:
        return {"loadings": loadings, "note": "no loading on a constant of this mechanism"}
    v = v / norm
    out = {"loadings": loadings, "decades": list(SCAN_DECADES), "ratio_by_run": {}}
    for i, (run, plain) in enumerate(zip(evidence.runs, evidence.residual_fns)):
        base = evidence.vector(i)
        rows = []
        for step in SCAN_DECADES:
            r = plain(base + step * v)
            rss = sum_of_squares(r) if np.isfinite(r).all() else float("nan")
            rows.append(rss / evidence.rss_recomputed[i])
        out["ratio_by_run"][run.label] = rows
    return out


@dataclass
class ScoredCandidate:
    rewrite: Rewrite
    results: list = field(default_factory=list, repr=False)
    log10_scale: float = float("nan")
    rss_child: list[float] = field(default_factory=list)
    ratio: float = float("nan")
    threshold: float = float("nan")
    n_eff_total: float = float("nan")
    dof: float = float("nan")
    n_removed: int = 0
    verdict: str = "unscored"
    message: str = ""
    warm_start: list[dict] = field(default_factory=list)
    #: `reachability`'s verdict on an accepted candidate (None: not tested)
    reachability: dict = None
    level: float = LEVEL
    multistart: int = SCORE_MULTISTART

    @property
    def child(self):
        return mech_mod.from_document(self.rewrite.document)


def _with_derived(mech, run, log10: dict) -> dict:
    """The parent's constants BY NAME, with every closure-derived one added under its
    plain name (`k_4~closure` as `k_4`): a rewrite's warm start may read a reverse
    that closure derives rather than fits (the Briggs-Haldane lump reads k_-p; on
    the fully reversible closure spec that is k_-4, and the embedding point raised
    a KeyError, 2026-09-30)."""
    if not getattr(mech, "derived_names", ()):
        return log10
    from tcat_kinetics import thermo
    cm = thermo.closure_map(mech, run.temperature_K)
    full = np.log10(np.asarray(cm.extend_log10(np.asarray([log10[n] for n in mech.constant_names]))))
    out = dict(log10)
    for j, name in enumerate(mech.derived_names):
        out.setdefault(name.split("~")[0], float(full[len(mech.constant_names) + j]))
    return out


def per_temperature_verdict(results, ratio: float, threshold: float) -> tuple[str, str]:
    """The per-temperature gate: one function, read by the scoring fit AND the
    winner's guarded refit, so the two cannot judge a child by different rules
    (`joint_verdict` is its joint twin).

    The certificate comes before the ratio: a refit whose trajectory is not a
    solution of the equations on any run is `refit-inadmissible` whatever its
    residual says, because an unconverged trajectory can fit better than any
    solution. Otherwise the F-form threshold decides; a ratio that is not a
    number fails it.

    Until 2026-11-12 only the scoring fit was judged. The guarded refit -- the
    fit whose constants and intervals the report carries and the next rung
    reads -- updated the ratio and kept the scoring verdict, and the tool then
    stamped it `accepted`: a winner whose guarded refit missed the threshold or
    the certificate was reported accepted on the strength of a different fit.
    """
    inadmissible = [r.label for r in results
                    if r.newton_residual_max is None or not np.isfinite(r.newton_residual_max)
                    or r.newton_residual_max > NEWTON_ADMISSIBLE
                    or not np.isfinite(r.residual_sum_of_squares)]
    if inadmissible:
        return ("refit-inadmissible",
                f"the refit's trajectory is not a solution of the equations on "
                f"{inadmissible} (certificate above {NEWTON_ADMISSIBLE:g})")
    if np.isfinite(ratio) and ratio <= threshold:
        return "accepted", ""
    return "rejected", ""


def parent_scale(settings: dict) -> str:
    """The parent fit's `scale` policy, as its provenance recorded it (absent = the
    fitter's default, `fitted`). A child refit under another policy would be scored
    against a parent it does not nest in: a held scale fitted free (or a free one
    held) moves the residual for a reason that is not the limit being tested."""
    scale = settings.get("scale", "fitted")
    try:
        _fit.resolve_scale(scale)
    except ValueError as exc:
        raise EvidenceMismatch(f"the parent fit's recorded scale: {exc}") from None
    return scale


def joint_scale_pins(settings: dict, runs) -> dict | None:
    """The joint fitter's pins for the parent's `scale` policy, exactly as tcat-fit
    builds them: `physical` holds the campaign's physical scale, a number holds that
    value, `fitted` holds nothing."""
    policy, value = _fit.resolve_scale(parent_scale(settings))
    if policy == "fitted":
        return None
    if policy == "value":
        return {"log10_scale": value}
    physical = _data.campaign_physical_scale(runs)
    if physical is None:
        raise EvidenceMismatch("the parent fit held scale=physical, and the rebuilt runs' "
                               "records do not all state the physical site-count scale")
    return {"log10_scale": physical}


def score_candidate(rewrite: Rewrite, evidence: ParentEvidence, *, level: float = LEVEL,
                    multistart: int = SCORE_MULTISTART, log=None) -> ScoredCandidate:
    """Refit the child warm from the parent and apply the gate."""
    child = mech_mod.from_document(rewrite.document)
    settings = evidence.settings
    scored = ScoredCandidate(rewrite=rewrite, level=level, multistart=multistart)
    seeds = []
    for i in range(len(evidence.runs)):
        warm = rewrite.warm_start(_with_derived(evidence.mech, evidence.runs[i], evidence.log10[i]))
        scored.warm_start.append(warm)
        seeds.append(np.asarray([warm[n] for n in child.constant_names] + [evidence.log10_scale[i]]))

    n_runs = len(evidence.runs)
    scored.n_removed = n_runs * rewrite.n_removed
    scored.n_eff_total = float(sum(evidence.n_eff))
    scored.dof = max(scored.n_eff_total - evidence.n_parameters, 1.0)
    scored.threshold = _threshold.f_form_threshold(
        scored.n_eff_total, evidence.n_parameters, n_removed=max(scored.n_removed, 1), level=level)
    try:
        # Residual only: the guards (audit, rise test, geometry) are what makes a
        # fit cost 84 s a temperature, and a candidate needs none of them -- the
        # WINNER is refitted with the guards on before anything reads an interval.
        results, log10_scale = _fit.fit_campaign(
            child, evidence.runs, n_multistart=multistart,
            max_nfev=min(int(settings.get("max_nfev", 400)), SCORE_MAX_NFEV),
            censoring=settings.get("censoring", "ignore"),
            seeds=seeds, solver=settings.get("solver"), guards=False,
            scale=parent_scale(settings))
    except Exception as exc:                          # noqa: BLE001 -- recorded, never hidden
        scored.verdict = "refit-failed"
        scored.message = f"{type(exc).__name__}: {exc}"
        if log:
            log(f"  {rewrite.move}{rewrite.steps}: refit failed: {scored.message}")
        return scored
    scored.results = list(results)
    scored.log10_scale = float(log10_scale)
    scored.rss_child = [float(r.residual_sum_of_squares) for r in results]
    scored.ratio = math.fsum(scored.rss_child) / evidence.rss_total
    scored.verdict, scored.message = per_temperature_verdict(results, scored.ratio, scored.threshold)
    if log:
        log(f"  {rewrite.move}{rewrite.steps}: ratio {scored.ratio:.4f} vs threshold "
            f"{scored.threshold:.4f} -> {scored.verdict}")
    return scored


def refit_with_guards(scored: ScoredCandidate, evidence: ParentEvidence, *,
                      multistart: int = SCORE_MULTISTART) -> ScoredCandidate:
    """The winner's guarded refit: the evidence a further rung reads (geometry,
    identifiability) and the report's intervals.

    ONE descent from the scoring's own warm start (the embedding point), at the
    full budget -- not a second `least_squares` restarted from the scoring fit's
    end point. A restart re-initialises the trust region at a point the first
    descent stopped at on `ftol`, and on a ridge spanning >20 decades its first
    steps depend on the last bits of that point: measured 2026-10-12 on the joint
    path, the restart stayed in the box on arm64 and walked far into another
    basin on x86, while a single descent from the warm start agreed on both.

    The verdict is re-judged here by `per_temperature_verdict`, the scoring
    path's own gate: the report quotes this fit, so this fit is what passes or
    fails."""
    child = scored.child
    seeds = [np.asarray([warm[n] for n in child.constant_names] + [evidence.log10_scale[i]],
                        dtype=float)
             for i, warm in enumerate(scored.warm_start)]
    results, log10_scale = _fit.fit_campaign(
        child, evidence.runs, n_multistart=multistart,
        max_nfev=int(evidence.settings.get("max_nfev", 400)),
        censoring=evidence.settings.get("censoring", "ignore"),
        seeds=seeds, solver=evidence.settings.get("solver"), guards=True,
        scale=parent_scale(evidence.settings))
    scored.results = list(results)
    scored.log10_scale = float(log10_scale)
    scored.rss_child = [float(r.residual_sum_of_squares) for r in results]
    scored.ratio = math.fsum(scored.rss_child) / evidence.rss_total
    # re-judged on THIS fit, by the same gate as the scoring fit
    scored.verdict, scored.message = per_temperature_verdict(results, scored.ratio, scored.threshold)
    return scored


def score_candidates_parallel(rewrites, evidence: ParentEvidence, *, level: float = LEVEL,
                              multistart: int = SCORE_MULTISTART, workers: int = SCORE_WORKERS,
                              log=None) -> list[ScoredCandidate]:
    """`score_candidate` over every rewrite, in worker processes.

    Each worker imports JAX afresh and compiles its own mechanism, which is
    cheaper than the serial wall time it replaces. Results come back in order.
    Falls back to serial when a pool cannot be started (a sandboxed runner).
    """
    import concurrent.futures as cf

    joint = getattr(evidence, "kind", "") == "joint"
    serial = score_candidate_joint if joint else score_candidate
    if workers <= 1 or len(rewrites) <= 1:
        return [serial(rw, evidence, level=level, multistart=multistart, log=log)
                for rw in rewrites]
    if joint:
        # A JointEvidence is plain data (model arrays, mechanism document, runs).
        portable = evidence
    else:
        # The residual closures are not picklable and a worker rebuilds them; ship
        # the evidence without them.
        portable = ParentEvidence(mech=evidence.mech, runs=evidence.runs, settings=evidence.settings,
                                  log10=evidence.log10, log10_scale=evidence.log10_scale,
                                  rss_reported=evidence.rss_reported,
                                  rss_recomputed=evidence.rss_recomputed, n_eff=evidence.n_eff)
    try:
        ctx = __import__("multiprocessing").get_context("spawn")
        with cf.ProcessPoolExecutor(max_workers=min(workers, len(rewrites)), mp_context=ctx) as pool:
            futures = [pool.submit(_score_in_worker, rw, portable, level, multistart)
                       for rw in rewrites]
            scored = [f.result() for f in futures]
    except Exception as exc:                          # noqa: BLE001 -- serial is always available
        if log:
            log(f"  parallel scoring unavailable ({type(exc).__name__}: {exc}); scoring serially")
        return [serial(rw, evidence, level=level, multistart=multistart, log=log)
                for rw in rewrites]
    if log:
        for s_ in scored:
            log(f"  {s_.rewrite.move}{s_.rewrite.steps}: ratio {s_.ratio:.4f} vs threshold "
                f"{s_.threshold:.4f} -> {s_.verdict}" if np.isfinite(s_.ratio)
                else f"  {s_.rewrite.move}{s_.rewrite.steps}: {s_.verdict}: {s_.message}")
    return scored


def _score_in_worker(rewrite, evidence, level, multistart):
    if getattr(evidence, "kind", "") == "joint":
        return score_candidate_joint(rewrite, evidence, level=level, multistart=multistart)
    return score_candidate(rewrite, evidence, level=level, multistart=multistart)


def as_row(scored: ScoredCandidate, evidence: ParentEvidence, *, proposed_from: dict,
           direction_scan_result: dict | None) -> dict:
    """One report row, READ from the objects, never stamped as literals."""
    rw = scored.rewrite
    row = {
        "move": rw.move,
        "steps": list(rw.steps),
        "derivation": rw.derivation,
        "parameters_removed": list(rw.removed),
        "parameters_added": list(rw.added),
        "n_removed_per_run": rw.n_removed,
        "proposed_from": proposed_from,
        "direction_scan": direction_scan_result,
        "warm_start": scored.warm_start,
        "rss_parent": {"reported": evidence.rss_reported, "recomputed": evidence.rss_recomputed,
                       "total": evidence.rss_total},
        "rss_child": {"per_run": scored.rss_child,
                      "total": math.fsum(scored.rss_child) if scored.rss_child else None},
        "ratio": scored.ratio if np.isfinite(scored.ratio) else None,
        "ratio_by_run": [c / p for c, p in zip(scored.rss_child, evidence.rss_recomputed)],
        "n_eff": evidence.n_eff,
        "n_eff_total": scored.n_eff_total,
        "n_parameters_parent": evidence.n_parameters,
        "n_removed": scored.n_removed,
        "dof": scored.dof,
        "threshold": scored.threshold,
        "level": scored.level,
        "multistart": scored.multistart,
        "verdict": scored.verdict,
        "message": scored.message,
        "reachability": dict(scored.reachability) if scored.reachability else None,
        "child_spec_id": rw.document["spec_id"],
        "child_n_free_constants": mech_mod.from_document(rw.document).n_constants,
        "relations": list(rw.relations),
        "eliminated": dict(rw.eliminated),
        "rate_law": dict(rw.rate_law),
    }
    if scored.results and hasattr(scored.results[0], "theta"):
        r = scored.results[0]
        row["child_fit"] = {
            "kind": "joint",
            "parameters": list(r.names),
            "theta": [float(v) for v in r.theta],
            "stderr": [float(v) for v in r.stderr()],
            "per_run_r_squared": [float(v) for v in r.per_run_r2],
            "jacobian_source": r.jacobian_source,
            "beyond_linearization": [bool(b) for b in r.beyond_linearization],
            "geometry": r.geometry,
            "converged": bool(r.converged),
        }
    elif scored.results:
        row["child_fit"] = {
            "log10_scale": scored.log10_scale,
            "runs": [{
                "label": r.label,
                "constants": list(r.constant_names),
                "log10_k": [float(v) for v in r.log10_k],
                "r_squared": float(r.r_squared),
                "newton_residual_max": (float(r.newton_residual_max)
                                        if r.newton_residual_max is not None else None),
                "jacobian_source": r.jacobian_source,
                "identifiable": [bool(b) for b in r.identifiable],
                # constants determined only through the anchor's held scale, which
                # the anchor did not identify: not counted identifiable above
                "conditional_on": {str(k): list(v)
                                   for k, v in (getattr(r, "conditional_on", None) or {}).items()},
                "multistart_total": int(r.multistart_total),
                "multistart_refused": int(r.multistart_refused),
                "geometry": r.geometry,
            } for r in scored.results],
        }
    return json.loads(json.dumps(row, default=_jsonable))


def _jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.bool_,)):
        return bool(value)
    raise TypeError(f"not JSON serialisable: {type(value).__name__}")


# ------------------------------------------------------------ reachability

def _furthest_in_box(p0, d, lo, hi, free=(), gain=None, ineq=None):
    """The largest t with p0 + t d + sum_k u_k free_k inside [lo, hi] for SOME u
    (a linear programme), and the point there; None when no t is feasible. The free
    directions are the limit's other removed directions -- a joint species limit
    removes an (enthalpy, entropy) pair, and the entropy it lands on is not the
    limit's to fix."""
    from scipy.optimize import linprog

    F = np.column_stack([d] + [np.asarray(f, dtype=float) for f in free])
    lo, hi, p0 = (np.asarray(v, dtype=float) for v in (lo, hi, p0))
    # maximise the limit's PROGRESS: t, plus gain_k u_k for a free direction that
    # also advances it (a species limit sends G = H - T S up, so its entropy
    # direction advances the limit at -T per J/(mol K))
    c = np.zeros(F.shape[1]); c[0] = -1.0
    if gain is not None:
        c[1:] = -np.asarray(gain, dtype=float)
    A = np.vstack([F, -F]); b = np.concatenate([hi - p0, p0 - lo])
    if ineq is not None:
        # the parent's linear constraints C x >= c along the same line
        C, cc = ineq
        A = np.vstack([A, -(C @ F)]); b = np.concatenate([b, C @ p0 - cc])
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * F.shape[1], method="highs")
    if res.status == 3:                                        # unbounded: the box never binds
        return np.inf, None
    if not res.success:
        return None, None
    return float(res.x[0]), p0 + F @ res.x


def _box_distance(p0, F, lo, hi, ineq=None, names=None) -> dict:
    """How far the limit's affine set through the child is from the parent's box.

    A phase-1 linear programme: the smallest summed violation, each parameter's
    in units of its own box width (and each linear constraint's in its own units),
    over every point p0 + F x. Reported where `_furthest_in_box` finds no feasible
    point, so an infeasible limit carries a size and the parameters that leave the
    box, not a bare `inf`."""
    from scipy.optimize import linprog

    p0, lo, hi = (np.asarray(v, dtype=float) for v in (p0, lo, hi))
    F = np.asarray(F, dtype=float)
    n, k = F.shape
    width = np.where(np.isfinite(hi - lo) & (hi > lo), hi - lo, 1.0)
    m = 0 if ineq is None else np.asarray(ineq[0]).shape[0]
    # variables: x (k, free), u (n, above hi), l (n, below lo), v (m, constraints)
    c = np.concatenate([np.zeros(k), np.ones(2 * n), np.ones(m)])
    rows, rhs = [], []
    # p0 + F x - hi <= width u   and   lo - p0 - F x <= width l
    rows.append(np.hstack([F, -np.diag(width), np.zeros((n, n)), np.zeros((n, m))]))
    rhs.append(hi - p0)
    rows.append(np.hstack([-F, np.zeros((n, n)), -np.diag(width), np.zeros((n, m))]))
    rhs.append(p0 - lo)
    if m:
        C, cc = (np.asarray(v, dtype=float) for v in ineq)
        # C (p0 + F x) >= cc - v
        rows.append(np.hstack([-(C @ F), np.zeros((m, 2 * n)), -np.eye(m)]))
        rhs.append(C @ p0 - cc)
    bounds = [(None, None)] * k + [(0, None)] * (2 * n + m)
    res = linprog(c, A_ub=np.vstack(rows), b_ub=np.concatenate(rhs), bounds=bounds, method="highs")
    if not res.success:
        return {"computed": False, "message": res.message}
    u, l = res.x[k:k + n], res.x[k + n:k + 2 * n]
    v = res.x[k + 2 * n:]
    frac = np.maximum(u, l)
    names = list(names) if names is not None else [str(j) for j in range(n)]
    return {"computed": True,
            "max_fraction_of_box": float(frac.max(initial=0.0)),
            "violated": {names[j]: round(float(frac[j]), 6) for j in np.argsort(-frac) if frac[j] > 1e-9},
            "constraint_violation": float(v.max(initial=0.0)) if m else 0.0}


#: A child that fits BETTER than its parent by more than the gate's own margin
#: means the parent is not an optimum. The F-form gate treats a child within
#: (threshold - 1) ABOVE the parent's residual as indistinguishable from it; the
#: same margin BELOW is the smallest improvement this test can tell from noise.
#: And a REACHABLE child is a point of the parent's own box (the parent pushed to
#: the edge reproduces it), so the parent's family contains that fit: the parent
#: fit stopped short of its floor (met on measured data: reachable children
#: clearly better than the parent they were limits of).
def parent_not_optimal(scored: ScoredCandidate) -> bool:
    reach = scored.reachability or {}
    return bool(reach.get("reachable") and np.isfinite(scored.ratio)
                and np.isfinite(scored.threshold)
                and scored.ratio < 1.0 - (scored.threshold - 1.0))


def reachability(scored: ScoredCandidate, evidence, direction: dict, free=(), gain=None) -> dict:
    """Is the child REACHABLE inside the parent's physical box? (PI, 2026-09-30.)

    A limit at infinity leaves the parent's box by construction (a species limit
    puts the species above the transition state that consumes it; a fast-step
    limit exceeds its bound). The limit is physical only if the parent, pushed
    along the limit's direction until the first bound is reached, already
    reproduces the child: the child's optimum is mapped back to the parent's
    coordinates (the representative nearest the parent's own optimum), moved
    along `direction` as far as the box allows, and the parent's residual there
    is held to the child's with the same F-form threshold the gate uses.

    Returns {"reachable", "ratio" (RSS parent-at-edge / RSS child), "t" (how far
    along the direction the box allowed), "message"}.
    """
    if not direction or not scored.results:
        return {"reachable": True, "ratio": float("nan"), "t": float("nan"),
                "message": "no limit direction to test"}
    joint = getattr(evidence, "kind", None) == "joint"
    child_mech = mech_mod.from_document(scored.rewrite.document)
    rss_child = math.fsum(scored.rss_child)
    rss_edge, ts = 0.0, []
    if joint:
        from tcat_kinetics.thermo_model import build_from_spec

        parent = evidence.model
        child = build_from_spec(child_mech, evidence.runs, solver=evidence.settings.get("solver"))
        theta_c = np.asarray(scored.results[0].theta, dtype=float)
        d = np.asarray([direction.get(n, 0.0) for n in parent.names], dtype=float)
        fr = [np.asarray([f.get(n, 0.0) for n in parent.names], dtype=float) for f in free]
        if child.inner is not None:                      # a landscape child: through the structure
            s = child.to_structure(theta_c)
            p0 = np.asarray(parent.from_structure(s) if parent.inner is not None else s, dtype=float)
        else:
            # a child in the parent's own coordinates less the removed ones (an
            # equilibration): the parent's optimum with the shared names set to the
            # child's values, and every parameter the child lacks free
            p0 = np.asarray(evidence.theta, dtype=float).copy()
            cvals = dict(zip(child.names, theta_c))
            for j, n in enumerate(parent.names):
                if n in cvals:
                    p0[j] = cvals[n]
                elif abs(d[j]) < 1e-12:
                    e = np.zeros(parent.n_params); e[j] = 1.0; fr.append(e)
        g = list(gain or []) + [0.0] * (len(fr) - len(gain or []))
        ineq = ((parent.constraint_A, parent.constraint_b)
                if getattr(parent, "constraint_A", None) is not None else None)
        t, point = _furthest_in_box(p0, d, parent.lower, parent.upper, fr, g, ineq)
        if t is None or point is None:
            dist = _box_distance(p0, np.column_stack([d] + [np.asarray(f, dtype=float) for f in fr]),
                                 parent.lower, parent.upper, ineq, parent.names)
            return {"reachable": False, "ratio": float("inf"), "t": float("nan"), "infeasible": True,
                    "distance": dist,
                    "message": "no point on the limit's directions through the child lies inside the "
                               "parent's box" + (f" (off by up to {dist['max_fraction_of_box']:.3g} of "
                               f"a box width: {', '.join(list(dist['violated'])[:4])})"
                               if dist.get("computed") else "")}
        rss_edge = math.fsum(sum_of_squares(r) for r in joint_residuals(parent, point))
        ts.append(t)
        parent_point = {"parameters": list(parent.names), "values": [float(v) for v in point]}
    else:
        parent_points = []
        names = list(evidence.mech.constant_names)
        kb = _fit.constant_bounds(evidence.mech)
        d = np.asarray([direction.get(n, 0.0) for n in names], dtype=float)
        for i, run in enumerate(evidence.runs):
            def f(P, run=run):
                warm = scored.rewrite.warm_start(_with_derived(evidence.mech, run, dict(zip(names, P))))
                return np.asarray([warm[n] for n in child_mech.constant_names], dtype=float)
            P_opt = np.asarray([evidence.log10[i][n] for n in names], dtype=float)
            base = f(P_opt)
            W = np.column_stack([f(P_opt + np.eye(len(names))[j]) - base for j in range(len(names))])
            theta_c = np.asarray(scored.results[i].log10_k, dtype=float)
            P0 = P_opt + np.linalg.pinv(W, rcond=1e-10) @ (theta_c - base)
            t, point = _furthest_in_box(P0, d, kb[:, 0], kb[:, 1])
            if t is None or point is None:
                dist = _box_distance(P0, d[:, None], kb[:, 0], kb[:, 1], None, names)
                return {"reachable": False, "ratio": float("inf"), "t": float("nan"), "infeasible": True,
                        "distance": dist,
                        "message": f"{run.label}: no point on the limit's line through the child lies "
                                   "inside the parent's box"}
            parent_points.append({"run": run.label, "parameters": list(names) + ["log10_scale"],
                                  "values": [float(v) for v in point]
                                  + [float(scored.results[i].log10_scale)]})
            plain = _plain_residual(evidence.mech, run, evidence.settings)
            r = plain(np.concatenate([point, [scored.results[i].log10_scale]]))
            rss_edge += sum_of_squares(r)
            ts.append(t)
    ratio = rss_edge / rss_child if rss_child > 0 else float("inf")
    ok = bool(np.isfinite(ratio) and ratio <= scored.threshold)
    msg = (f"the parent at the edge of its box along the limit (t = {min(ts):.3g}) reproduces the "
           f"child to a residual ratio {ratio:.4g} against the gate's {scored.threshold:.4g}")
    if not ok:
        msg = ("unreachable: " + msg + " -- the child relies on a regime the parent's physical "
               "bounds exclude")
    total = getattr(evidence, "rss_total", None)
    return {"reachable": ok, "ratio": float(ratio), "t": float(min(ts)), "message": msg,
            # the parent pushed along the limit to the edge of its box: where a
            # parent refit starts when the child beats the parent (`parent_not_optimal`)
            "parent_point": parent_point if joint else parent_points,
            "parent_rss_ratio": float(rss_edge / total) if total else float("nan")}


def in_box_probe(scored: ScoredCandidate, evidence, direction: dict, free=(), gain=None) -> dict:
    """The child's in-box basin, for a joint winner whose optimum left the box.

    PI design, 2026-10-11: when the winner's reachability
    LP is infeasible, refit the child ALSO from the in-box embedding point -- the
    parent's optimum pushed along the limit to the edge of its box, embedded in the
    child -- as one descent at the full budget, guards off. If that child passes the
    gate and is reachable while the out-of-box one fits better, the limit is
    `undetermined`: the data hold one fit inside the parent's physical box and a
    better one outside it, and which the ladder reports must not be decided by
    where an optimiser happened to stop. Otherwise it stays `unreachable`.
    Returns {"verdict", "in_box": {...}, "out_of_box_ratio"}.
    """
    from tcat_kinetics.thermo_model import build_from_spec
    from tcat_fit import joint as _joint

    parent = evidence.model
    child = mech_mod.from_document(scored.rewrite.document)
    child_model = build_from_spec(child, evidence.runs, solver=evidence.settings.get("solver"))
    d = np.asarray([direction.get(n, 0.0) for n in parent.names], dtype=float)
    fr = [np.asarray([f.get(n, 0.0) for n in parent.names], dtype=float) for f in free]
    g = list(gain or []) + [0.0] * (len(fr) - len(gain or []))
    ineq = ((parent.constraint_A, parent.constraint_b)
            if getattr(parent, "constraint_A", None) is not None else None)
    t, p_edge = _furthest_in_box(np.asarray(evidence.theta, dtype=float), d, parent.lower, parent.upper,
                                 fr, g, ineq)
    out = {"out_of_box_ratio": float(scored.ratio)}
    if p_edge is None or not np.isfinite(t):
        out.update(verdict="unreachable", in_box=None,
                   message="the parent's own optimum has no in-box point along the limit")
        return out
    x0 = _joint.warm_start_from_parent(child_model, parent, p_edge)
    result = _joint.fit_joint(child_model, x0, n_multistart=1,
                              max_nfev=int(evidence.settings.get("max_nfev", 600)),
                              seed_label=f"{child.spec_id}:reduce:in-box", guards=False)
    probe = ScoredCandidate(rewrite=scored.rewrite, level=scored.level, multistart=1)
    probe.threshold, probe.n_removed = scored.threshold, scored.n_removed
    probe.results = [result]
    probe.rss_child = [sum_of_squares(r) for r in joint_residuals(child_model, result.theta)]
    probe.ratio = math.fsum(probe.rss_child) / evidence.rss_total
    probe.verdict, probe.message = joint_verdict(
        result.rss, result.newton_residual_max, probe.ratio, probe.threshold)
    reach = reachability(probe, evidence, direction, free, gain) if probe.verdict == "accepted" else None
    in_box = {"ratio": probe.ratio, "gate_verdict": probe.verdict,
              "reachable": bool(reach and reach["reachable"]),
              "reach_ratio": None if reach is None else reach["ratio"],
              "child_point": {"parameters": list(child_model.names),
                              "values": [float(v) for v in result.theta]}}
    undetermined = (probe.verdict == "accepted" and in_box["reachable"]
                    and np.isfinite(scored.ratio) and scored.ratio < probe.ratio)
    out.update(verdict="undetermined" if undetermined else "unreachable", in_box=in_box)
    return out
