function tensorEstimate = cp_reconstruct(factors)
%CP_RECONSTRUCT Form a dense tensor from CP factor matrices.
%
%   Z = CP_RECONSTRUCT(FACTORS) accepts a cell array whose N entries have
%   sizes I_n-by-R and returns the I_1-by-...-by-I_N dense CP tensor.
%   Entry (i_1,...,i_N) is sum_r prod_n FACTORS{n}(i_n,r).
%
%   The output contains prod_n I_n elements. Use the observed predictions
%   returned by CP_GAMP when allocating this dense array would be impractical.

if ~iscell(factors) || numel(factors) < 2
    error('cp_gamp:InvalidFactors', ...
        'Factors must be a cell array containing at least two matrices.');
end

numberOfModes = numel(factors);
dimensions = zeros(1, numberOfModes);
rankValue = [];
for mode = 1:numberOfModes
    factor = factors{mode};
    validateattributes(factor, {'numeric'}, {'2d', 'real', 'finite'});
    if isempty(rankValue)
        rankValue = size(factor, 2);
        if rankValue < 1
            error('cp_gamp:InvalidFactors', 'Factor rank must be positive.');
        end
    elseif size(factor, 2) ~= rankValue
        error('cp_gamp:InvalidFactors', ...
            'Every factor matrix must have the same number of columns.');
    end
    dimensions(mode) = size(factor, 1);
end

% This is the Khatri-Rao product ordered for MATLAB column-major mode-1
% matricization: mode 2 varies fastest and mode N varies slowest.
khatriRao = factors{numberOfModes};
for mode = numberOfModes - 1:-1:2
    khatriRao = columnwiseKronecker(khatriRao, factors{mode});
end

modeOne = factors{1} * khatriRao.';
tensorEstimate = reshape(modeOne, dimensions);
end

function product = columnwiseKronecker(left, right)
% Form a Khatri-Rao product without depending on a tensor toolbox.
numberOfColumns = size(left, 2);
if size(right, 2) ~= numberOfColumns
    error('cp_gamp:InvalidFactors', ...
        'Khatri-Rao inputs must have the same number of columns.');
end
leftRows = size(left, 1);
rightRows = size(right, 1);
product = reshape( ...
    reshape(right, rightRows, 1, numberOfColumns) .* ...
    reshape(left, 1, leftRows, numberOfColumns), ...
    rightRows * leftRows, numberOfColumns);
end
