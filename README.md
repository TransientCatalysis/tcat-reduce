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

Four moves, each a limit of the parent, each read off the fit's flat directions the way
Maiwald et al. (2016) classify a parameter driven to its limit. None assumes a step
irreversible: k_-i → 0 alone sets one K_i → ∞ and breaks the cycle constraint that
thermodynamic closure enforces, so that limit is recorded as unsupported, never taken.

| move | limit | what the child carries |
|---|---|---|
| `equilibrate(i)` | k_i, k_-i → ∞ at fixed K_i | `constraint: {kind: equilibrated}`, one free `K{i}` in place of two; when the step joins two adsorbates this is species pooling. On a closure-constrained step K_i is *derived* (`equilibrated: true` on the closure constraint) and only k_i goes. |
| `qss(X)` | k_j → ∞ at fixed Q = k_-p / k_j, X the one-producer one-consumer intermediate of steps p and j | Briggs–Haldane: one merged step with p's constant over `1 + Q m`; a reversible consumer gives the merged step a reverse k_-p k_-j / k_j (derived when either step carried closure). Q → 0 is `merge`, Q → ∞ is `lump`. |
| `merge(i, j)` | k_j → ∞ with the intermediate quasi-steady at zero (irreversible consumer) | steps i and j become one, the intermediate is removed |
| `lump(i, j)` | K_i → 0, k_j → ∞ at fixed product, i equilibrated | one step carrying K_i k_j with the released site as a divisor (`rate_law.site_exponent`) |

**Two parameterisations.** On a per-temperature fit the moves act on rate constants and the
gate pools the runs. On a joint (thermodynamically consistent) fit the same moves act on the
physical parameters: an equilibrated step drops its (prefactor, barrier) pair and its K comes
from the fitted (ΔH, ΔS) -- nothing is added; a Briggs–Haldane Q gets an (ΔH_Q, ΔS_Q) pair,
a barrier difference. The child is refitted jointly through `tcat_fit.joint.fit_joint`, warm
from the parent's joint optimum (`warm_start_from_parent`, by lineage; the Q pair regressed
from the parent's ratio at the run temperatures).

Each candidate is refitted **warm from the parent's optimum** (the embedding point) through
`tcat_fit.fit.fit_campaign`, and accepted when the F-form likelihood-ratio gate at the
effective sample size allows the residual rise (`tcat_fit.threshold`). **The best-ratio
candidate is minted whether or not the gate accepted it** -- the declaration asks for that --
with the verdict, every candidate's cost, the direction scans and the closed-form rate laws in
`reduce-report.json`. The child re-enters `tcat-fit` as the parent did (`--in <child> --in
<data…> --in <parent fit>` seeds its `K` from the parent's ratio).

Not here: `mbam` (declared; needs a geodesic on second derivatives this tree cannot certify)
and the axial bed -- each refused by name with its follow-up.

## Layout

```
src/tcat_reduce/network.py   the editing layer -- rewrite a step network under a limit; sympy
                             derives the eliminated coverages and Langmuir-Hinshelwood rate law
src/tcat_reduce/propose.py   flat directions -> candidate moves; unsupported limits recorded
src/tcat_reduce/score.py     rebuild the fit's runs from its provenance, reproduce the parent's
                             residual (a guard), warm refit, F-form gate
src/tcat_reduce/cli.py       the conforming shell
```

`LEVEL = 0.95`, `SCORE_MULTISTART = 1` and `MAX_CANDIDATES = 4` are constants of the method
name, not knobs (a different level is a different procedure).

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
