# Implementation notes

## Computational representation

The research scripts construct full Tensor Toolbox objects in every
iteration. The release stores the observed linear indices and their
subscripts, then evaluates CP products and mode-wise contractions only at
those entries. For a fixed number of modes, the dominant iteration cost is
proportional to the number of observations times the working rank. A dense
tensor is formed only when `result.tensor` is requested.

The observed-entry contractions were checked numerically against the Tensor
Toolbox contractions used by the research scripts. The maximum difference in
the check was below `5e-16`.

## Two Onsager updates

The synthetic research script uses the gain

```text
qGain = 1 - vq .* sum(vs .* excludedVariance)
qhat  = abar .* qGain + vq .* sum(shat .* excludedMean)
```

and clips `qGain` to `[0,1]`. This is `onsagerMode = '1'` and remains
the default for experiment reproduction.

The manuscript writes the correction with
`(shat.^2 - vs) .* excludedVariance`. That expression is implemented by
`onsagerMode = '2'`. It is exposed as a separate mode because silently
replacing the executed branch would prevent exact reproduction of the
research script.

## Damping order

The first iteration is undamped. In the original execution order, the second
iteration still uses the previous step of one for the prediction variance and
then switches the residual and factor-message damping to the configured step.
The release tracks these two step states separately. With identical data and
initial factors, the first two iterations agree with the research script to
approximately `1e-15`.

## Rank pruning

The EM update averages posterior activity probabilities over all factor
entries in all modes. A component is eligible for removal when its shared
activity probability is below `pruneThreshold` after the reconstruction has
stabilized. Before removal, an SVD-based safeguard supplies a lower bound on
the retained rank. This safeguard was present in the experiment code but is
not part of the asymptotic CP-GAMP derivation. Disable it with
`pruneSvdSafeguard = false` when studying the unprotected EM rule.

## Noise update

The experiment-compatible default delays the EM noise update until the
relative reconstruction change is below `1e-2`, then uses the CP
reconstruction residual plus posterior output variance. The `posterior`
residual option instead follows the posterior-moment form. Noise learning is
sensitive to premature updates in an over-specified model.
