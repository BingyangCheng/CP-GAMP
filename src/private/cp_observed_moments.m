function [meanValues, varianceValues] = ...
    cp_observed_moments(factors, factorVariances, subscripts)
%CP_OBSERVED_MOMENTS CP posterior mean and variance at selected entries.
%
%   SUBSCRIPTS is an M-by-N array whose rows are tensor indices. FACTORS{n}
%   and FACTORVARIANCES{n} contain independent approximate posterior moments
%   for the I_n-by-R factor entries. The function returns M-by-1 vectors and
%   never forms the full tensor.

numberOfModes = numel(factors);
numberOfObservations = size(subscripts, 1);
rankValue = size(factors{1}, 2);

meanProduct = ones(numberOfObservations, rankValue);
secondMomentProduct = ones(numberOfObservations, rankValue);
for mode = 1:numberOfModes
    % For one rank component, independence across modes turns a product's
    % second moment into the product of the factor second moments.
    rows = subscripts(:, mode);
    sampledMean = factors{mode}(rows, :);
    sampledVariance = factorVariances{mode}(rows, :);
    meanProduct = meanProduct .* sampledMean;
    secondMomentProduct = secondMomentProduct .* ...
        (abs(sampledMean).^2 + sampledVariance);
end

% The rank components are treated as independent, so their means and
% variances add. Clamp small negative roundoff to zero.
meanValues = sum(meanProduct, 2);
varianceValues = sum(secondMomentProduct - abs(meanProduct).^2, 2);
varianceValues = max(real(varianceValues), 0);
end
