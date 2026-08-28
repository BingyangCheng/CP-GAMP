function [posteriorMean, posteriorVariance, activity] = ...
    bg_denoise(effectiveMean, effectiveVariance, priorActivity)
%BG_DENOISE Bernoulli-Gaussian posterior moments in a scalar AWGN channel.
%
%   The entrywise pseudo-observation model is
%
%       effectiveMean = x + N(0, effectiveVariance),
%
%   with prior (1-lambda)*delta_0 + lambda*N(0,1). priorActivity contains
%   lambda for each entry. Outputs have the same size as the inputs, and
%   activity is the posterior probability that x belongs to the active slab.

% Algebraically equivalent log odds avoid subtracting two large Gaussian
% exponents. The prior active component is N(0,1).
effectiveVariance = max(effectiveVariance, realmin('double'));
priorActivity = min(max(priorActivity, realmin('double')), 1 - eps);

activeMean = effectiveMean ./ (1 + effectiveVariance);
activeVariance = effectiveVariance ./ (1 + effectiveVariance);

% Bound the squared pseudo-observation before evaluating the log likelihood
% ratio. This changes only values that would otherwise overflow double.
safeLimit = sqrt(realmax('double')) / 16;
safeMean = min(max(effectiveMean, -safeLimit), safeLimit);
logOdds = log(priorActivity) - log1p(-priorActivity) + 0.5 .* ( ...
    log(effectiveVariance) - log1p(effectiveVariance) + ...
    safeMean.^2 ./ (effectiveVariance .* (1 + effectiveVariance)));

% Evaluate the logistic function on two branches to avoid overflow in exp.
activity = zeros(size(logOdds));
positive = logOdds >= 0;
activity(positive) = 1 ./ (1 + exp(-logOdds(positive)));
expLogOdds = exp(logOdds(~positive));
activity(~positive) = expLogOdds ./ (1 + expLogOdds);

% Apply the laws of total expectation and total variance to the spike-and-slab
% posterior. The final maximum removes negative roundoff at machine precision.
posteriorMean = activity .* activeMean;
posteriorVariance = activity .* (activeVariance + activeMean.^2) ...
    - posteriorMean.^2;
posteriorVariance = max(posteriorVariance, 0);
end
