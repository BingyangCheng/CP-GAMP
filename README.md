# CP-GAMP

This repository is the official implementation of the ICDM 2026 paper
[*Large-Scale Bayesian Tensor Reconstruction via Approximate Message
Passing*](https://arxiv.org/abs/2505.16305). It contains a clean MATLAB
implementation of adaptive CP generalized approximate message passing
(CP-GAMP) for incomplete tensors with additive white Gaussian noise. The code
was reorganized from the research scripts.

## Requirements

- MATLAB. The release was tested with MATLAB R2024b Update 3.
- No MathWorks add-on toolbox or third-party tensor toolbox is required.

Earlier MATLAB releases have not yet been tested.

## Quick start

From the repository root, run:

```matlab
addpath('src')
run('examples/demo_synthetic.m')
```

The main interface is:

```matlab
options = cp_gamp_options(struct( ...
    'maxIterations', 1000, ...
    'minIterations', 0, ...
    'tolerance', 3e-4, ...
    'finalSvdRelativeThreshold', 0.1, ...
    'randomSeed', 1, ...
    'verbose', true));

result = cp_gamp(Y, observationMask, maximumRank, options);
Zhat = result.tensor;
```

`Y` and `observationMask` must have the same size. Only `Y(observationMask)`
is read, so unobserved entries may be zero or `NaN`. `maximumRank` is the
initial working rank. The returned structure includes factor posterior means
and variances, activity probabilities, the learned noise variance, the
retained component count, an SVD-based rank estimate, convergence history,
and the reconstructed tensor. `result.retainedRank` is the number of
components left after pruning. `result.estimatedRank` is computed from the
final factor matrix with the largest row dimension.

Set `returnTensor` to `false` when a dense output tensor would exceed memory.
The factor matrices and predictions at the observed entries are still
returned. Full-tensor convergence is evaluated from the factor matrices and
does not require a dense reconstruction. `result.elapsedTime` measures the
factor and message initialization, iterations, and final result construction.
It excludes observation-index and sparse-selector setup, and includes dense
reconstruction when `returnTensor` is `true`.

## Experimental and equation-level update modes

The default options reproduce the update branch executed by the
synthetic experiments. In particular, they use:

- `onsagerMode = '1'`;
- message step `0.05` after the undamped first iteration;
- a zero initialization for the final factor mode;
- full-tensor relative-change stopping with tolerance `3e-4` and no
  additional minimum-iteration requirement;
- pruning disabled above relative change `1e-1`, followed by the final
  Bernoulli cutoffs `0.3` below `1e-1` and `0.9` below `1e-3` for faster
  convergence;
- an SVD safeguard computed from the factor matrix with the largest row
  dimension;
- delayed noise learning.

The final SVD rank uses singular values greater than 10% of the largest
singular value by default. Use a 5% cutoff with:

```matlab
options = cp_gamp_options(struct('finalSvdRelativeThreshold', 0.05));
```

The complete Onsager term written in the manuscript is available separately:

```matlab
paperOptions = cp_gamp_options(struct( ...
    'onsagerMode', '2', ...
    'step', 0.05, ...
    'zeroLastFactor', false, ...
    'noiseResidual', 'posterior', ...
    'noiseUpdateRelChangeThreshold', inf));
```

These modes are not numerically interchangeable. See
[`docs/IMPLEMENTATION_NOTES.md`](docs/IMPLEMENTATION_NOTES.md) before reporting
results.

## Known limitations

- CP factorization is non-convex and AMP can be sensitive to initialization,
  observation rate, rank over-specification, and finite tensor dimensions.
  Use multiple seeds for reported results.
- The current public solver implements the real-valued AWGN observation
  channel and a unit-variance Bernoulli-Gaussian factor prior.
- The learned rank is a practical finite-dimensional estimate. The SVD
  safeguard prevents premature pruning but is not a theoretical rank test.
  A single-factor SVD can also be affected by CP component scaling.

## Citation

The current arXiv v3, revised on 29 August 2026, uses the title *Large-Scale
Bayesian Tensor Reconstruction via Approximate Message Passing* and records
acceptance at IEEE ICDM 2026. Until the proceedings DOI and page metadata are
available, please cite the updated arXiv record:

```bibtex
@misc{cheng2026largescalebayesiantensorreconstruction,
  title         = {Large-Scale Bayesian Tensor Reconstruction via Approximate Message Passing},
  author        = {Bingyang Cheng and Zhongtao Chen and Yichen Jin and Hao Zhang and Chen Zhang and Edmund Y. Lam and Yik-Chung Wu},
  year          = {2026},
  eprint        = {2505.16305},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2505.16305},
  url           = {https://arxiv.org/abs/2505.16305}
}
```

Machine-readable citation metadata are provided in
[`CITATION.cff`](CITATION.cff).

## Related work

CP-RAMP uses approximate message passing over the observed entries associated
with each factor row and prunes components to adapt the rank.
[CP-RAMP code](https://github.com/BingyangCheng/CP-RAMP)

If you use CP-RAMP, please cite the extended arXiv version of the paper
accepted at AAAI-27. [arXiv preprint](https://arxiv.org/abs/2612.07427)

```bibtex
@misc{cheng2026rankadaptive,
  title         = {Rank-Adaptive Bayesian Tensor Decomposition via Row-Wise Approximate Message Passing},
  author        = {Bingyang Cheng and Zhongtao Chen and Chen Zhang and Wei-Bin Kou and Jingreng Lei and Edmund Y. Lam and Yik-Chung WU},
  year          = {2026},
  eprint        = {2612.07427},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2612.07427},
  url           = {https://arxiv.org/abs/2612.07427}
}
```

## License

The code is released under the [MIT License](LICENSE).
