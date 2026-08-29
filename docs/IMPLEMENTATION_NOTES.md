# Implementation notes

## Computational representation

The authors' internal research implementation constructs full Tensor Toolbox
objects in every iteration. The release stores the observed linear indices
and their subscripts, then evaluates message-passing products and mode-wise
contractions only at those entries. For a fixed number of modes, the dominant
message-update cost is proportional to the number of observations times the
working rank. A dense tensor is formed only when `result.tensor` is requested.

The observed-entry contractions were checked numerically against the Tensor
Toolbox contractions used by the internal implementation. The maximum
difference in the check was below `5e-16`.

## Two Onsager updates

The internal synthetic experiment implementation uses the gain

```text
qGain = 1 - vq .* sum(vs .* excludedVariance)
qhat  = abar .* qGain + vq .* sum(shat .* excludedMean)
```

and clips `qGain` to `[0,1]`. This is `onsagerMode = '1'` and remains
the default for compatibility with the experimental update path.

The manuscript writes the correction with
`(shat.^2 - vs) .* excludedVariance`. That expression is implemented by
`onsagerMode = '2'`. It is exposed as a separate mode because silently
replacing the executed branch would prevent numerical agreement with the
experimental update path.

## Damping order

The first iteration is undamped. In the original execution order, the second
iteration still uses the previous step of one for the prediction variance and
then switches the residual and factor-message damping to the configured step.
The release tracks these two step states separately. With identical data and
initial factors, the first two iterations agree with the internal
implementation to approximately `1e-15`.

## Stopping criterion

The internal synthetic experiment implementation compares consecutive full
CP reconstructions and stops when

```text
||Z(t) - Z(t-1)||_F / ||Z(t-1)||_F < 3e-4.
```

The release evaluates this criterion after each factor update and pruning
step. The internal loop tests the same reconstructed state at the beginning
of its next pass; evaluating it immediately keeps the returned factors and
the recorded history on the same iteration and avoids an unused update. The
default `minIterations` is zero, so it adds no separate delay.

The Frobenius norms are computed from cross-products of the factor matrices.
This costs `O(R^2 sum_n I_n)` per iteration and does not allocate a dense
tensor. If the previous reconstruction has zero norm, the relative change is
set to infinity and stopping is deferred until the denominator is nonzero.

## Rank pruning

The EM update averages posterior activity probabilities over all factor
entries in all modes. A component is eligible for removal when its shared
activity probability is below the effective pruning threshold after the
reconstruction has stabilized. The release uses the paper-final threshold
schedule: the cutoff rises to `0.3` when the relative change is below `1e-1`,
then to `0.9` below `1e-3`. The paired `pruneLateRelChangeThresholds` and
`pruneLateActivityThresholds` options make this schedule explicit. Pruning is
disabled before the first relative-change breakpoint, so no separate base
threshold or convergence gate is needed.

Before removal, an SVD-based safeguard supplies a lower bound on the retained
component count. It is evaluated on the factor matrix whose tensor dimension
is largest; ties use the first such mode. This choice avoids using a shorter
factor matrix when tensor modes have unequal sizes. The safeguard was present
in the internal experiment implementation but is not part of the asymptotic
CP-GAMP derivation. Disable it with `pruneSvdSafeguard = false` when studying
the unprotected EM rule.

## Final rank reporting

The result reports two distinct quantities. `result.retainedRank` is the
number of components left by Bernoulli pruning after application of the SVD
safeguard. `result.estimatedRank` is computed independently from the final
largest-dimension factor matrix. It counts singular values greater than
`finalSvdRelativeThreshold` times the largest singular value. The default is
`0.1`, matching the 10% rule in the internal synthetic implementation; set it
to `0.05` for a 5% rule.

This SVD estimate uses the raw final factor matrix. CP component scaling is
not unique across modes, so it should be interpreted as a practical diagnostic.

## Noise update

The experiment-compatible default delays the EM noise update until the
relative reconstruction change is below `1e-2`, then uses the CP
reconstruction residual plus posterior output variance. The `posterior`
residual option instead follows the posterior-moment form. Noise learning is
sensitive to premature updates in an over-specified model.
