# tcat-reduce

Reduce a mechanism to the parameters its data can support. Implements the declared tool
[`tcat-reduce`](https://github.com/TransientCatalysis/tcat-tool-standard) under the
`limit-ladder` method: a `model-spec` in, a fit of that spec as evidence, a **reduced
`model-spec`** out, carrying `derived_from` and a one-line `derivation`.

```bash
tcat-reduce --in <model-spec> --in <fit of it> --param method=limit-ladder
tcat-reduce --in <model-spec> --in <fit of it> --param method=limit-ladder --target-parameters 6
```

## What it does, and what it does not

Estimability in `tcat-fit` **holds** parameters at prior values; every remaining estimate is
biased by however wrong those values are. A reduction **removes** them, by taking a limit of
the parent that is itself a valid model (Transtrum & Qiu 2014, 2016). The two are different
operations and this tool is the second one.

Five moves, each a limit of the parent (Maiwald et al. 2016 classify a parameter driven to
its limit this way). None assumes a step irreversible: k_-i → 0 alone sets one K_i → ∞ and
breaks the cycle constraint that thermodynamic closure enforces, so that limit is recorded as
unsupported, never taken. Every parent should itself be reversible and thermodynamically
consistent (closure at one temperature, detailed balance jointly); an irreversible fit is an
initial guess, not a model to reduce.

| move | limit | what the child carries |
|---|---|---|
| `equilibrate(i)` | k_i, k_-i → ∞ at fixed K_i | `constraint: {kind: equilibrated}`, one free `K{i}` in place of two; when the step joins two adsorbates this is species pooling. On a closure-constrained step K_i is *derived* (`equilibrated: true` on the closure constraint) and only k_i goes. |
| `qss(X)` | k_j → ∞ at fixed Q = k_-p / k_j, X the one-producer one-consumer intermediate of steps p and j | Briggs–Haldane: one merged step with p's constant over `1 + Q m`; a reversible consumer gives the merged step a reverse k_-p k_-j / k_j (derived when either step carried closure). Q → 0 is `merge`, Q → ∞ is `lump`. |
| `merge(i, j)` | k_j → ∞ with the intermediate quasi-steady at zero (irreversible consumer) | steps i and j become one, the intermediate is removed |
| `lump(i, j)` | K_i → 0, k_j → ∞ at fixed product, i equilibrated | one step carrying K_i k_j with the released site as a divisor (`rate_law.site_exponent`) |
| `vanish(X)` | every term carrying θ_X^p scaled by λ^p, θ_X ~ 1/λ, λ → ∞ (for X = `*`, the saturated surface) | X has no coverage; a scaled coverage w_X is an algebraic unknown fixed by X's own balance; the other constants survive as primed ratios k / k_ref^p. Compatible with closure: X cancels around the cycle. On a joint fit, X's free energy rises with every transition state fixed. |

**Proposing.** Every move of the grammar is scored by how much the residual responds along
its OWN limit direction (`||J d|| / ||d|| / sigma_1`), and proposed below `SENSITIVITY_CUT`.
Moves below `SENSITIVITY_TIE` (the numerical floor) are tied, and the tie goes to the move
that leaves the most later moves writable: a species limit before an equilibration
(`propose.winner_key`). Among the candidates the gate accepts, the least sensitive wins.

**Reachable.** A limit at infinity leaves the parent's physical box by construction, so an
accepted child must be reproduced by the parent pushed along the limit as far as its bounds
and linear constraints allow (`score.reachability`, a linear programme; a joint species limit
maximises free-energy progress). A child fitting better than any bounded parent is refused as
`unreachable`. Bounds on quantities a limit leaves fixed carry onto the child exactly, and so
do the parent's linear constraints (the joint model's reverse barriers). A joint child's
landscape coordinates are boxed by the image of the parent's box on the ORIGINAL parameters,
which the child carries in `extensions.inner_bounds` so the next rung reads it.

**Bounds passed to the evidence fit.** A joint fit given `--param bounds=...` (tcat-fit
0.3.0+) was optimised in a narrower box than its specification declares. The ladder reduces
that narrowed parent: the bounds are read from the fit's provenance, checked against its
report's `bounds_passed`, and carried onto every child as above. The emitted child declares
the derived box, its `derivation` names the passed bounds, and `reduce-report.json` records
them under `bounds_passed`, so a refit of the child stays inside the region it was reduced in.

**Two parameterisations.** On a per-temperature fit the moves act on rate constants and the
gate pools the runs. On a joint (thermodynamically consistent) fit the same moves act on the
physical parameters: an equilibrated step drops its (prefactor, barrier) pair and its K comes
from the fitted (ΔH, ΔS) -- nothing is added; a Briggs–Haldane Q gets an (ΔH_Q, ΔS_Q) pair,
a barrier difference. The child is refitted jointly through `tcat_fit.joint.fit_joint`, warm
from the parent's joint optimum (`warm_start_from_parent`, by lineage; the Q pair regressed
from the parent's ratio at the run temperatures).

Each candidate is refitted **warm from the parent's optimum** (the embedding point) through
`tcat_fit.fit.fit_campaign`, and accepted when the F-form likelihood-ratio gate at the
effective sample size allows the residual rise (`tcat_fit.threshold`) and the child is
reachable. The emitted `model-spec.json` is the **last child the gate accepted**: a ladder
(`--target-parameters`) walks on only from an accepted rung, and the candidate of the rung it
stops on, if that one was not accepted, stays in its rung of `reduce-report.json` and is not
what the artifact carries. When the first rung's best candidate is not accepted there is no
accepted child, and that candidate is minted with its verdict -- the declaration asks for
that. The report's top level says which case it is (`child_spec_id`,
`child_n_free_constants`, `child_verdict`, `child_rung`, `accepted_rungs`), and every rung
carries every candidate's cost, sensitivity, reachability and closed-form rate laws. The
child re-enters `tcat-fit` as the parent did (`--in <child> --in <data…> --in <parent fit>`
seeds its `K` from the parent's ratio).

Not here: `mbam` (declared; needs a geodesic on second derivatives this tree cannot certify)
and the axial bed -- each refused by name with its follow-up.

## Layout

```
src/tcat_reduce/network.py   the editing layer -- rewrite a step network under a limit; sympy
                             derives the eliminated coverages and Langmuir-Hinshelwood rate law
src/tcat_reduce/propose.py   every move scored by its own direction's sensitivity; the tie rule
src/tcat_reduce/score.py     rebuild the fit's runs from its provenance, reproduce the parent's
                             residual (a guard), warm refit, F-form gate, reachability
src/tcat_reduce/readout.py   a reduced joint model read as an energy landscape
src/tcat_reduce/cli.py       the conforming shell
```

`LEVEL = 0.95` and `SCORE_MULTISTART = 1` are constants of the method name, not knobs (a
different level is a different procedure). How many proposed limits each rung refits is the
hashed `max_candidates` parameter (contract 0.13.0); absent, it is `MAX_CANDIDATES = 4`.

## Install and check

```bash
pip install "git+https://github.com/TransientCatalysis/tcat-data-standard.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-tool-standard.git@main"   # private
pip install "git+https://github.com/TransientCatalysis/tcat-kinetics.git@main"
pip install "git+https://github.com/TransientCatalysis/tcat-fit.git@main"
pip install "git+https://github.com/jkitchin/discopt-mkm"
pip install -e ".[fit,dev]"

pytest -q -m "not slow"
tcat-conform tcat-reduce --as tcat-reduce
tcat-spoke fingerprint --check .
```

Quasi-equilibrated steps are integrated by `tcat-kinetics` as an index-1 DAE on the
gradientless path (see that repository's README); this spoke decides which step to
equilibrate, never how to integrate it.

## Contract

`tcat-tool-standard/CONTRACT.md` is normative. The `version` here is the contract version --
bump it only when the invocable surface changes; a code change re-hashes on its own through the
digest. Re-run `tcat-spoke fingerprint` in any commit touching `src/`.

MIT. Copyright (c) 2026 A. J. Medford and the TransientCatalysis collaboration.
