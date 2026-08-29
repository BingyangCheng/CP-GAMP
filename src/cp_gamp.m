function result = cp_gamp(observedTensor, observationMask, maximumRank, overrides)
%CP_GAMP Adaptive CP generalized approximate message passing.
%
%   RESULT = CP_GAMP(Y, MASK, MAXIMUMRANK) estimates a low-CP-rank tensor
%   from the entries Y(MASK). MASK must be a logical array with the same
%   size as Y. MAXIMUMRANK is the initial working rank; Bernoulli-Gaussian
%   EM activity updates may remove unsupported components.
%
%   RESULT = CP_GAMP(Y, MASK, MAXIMUMRANK, OPTIONS) accepts an option
%   structure created by CP_GAMP_OPTIONS. Message updates use only observed
%   entries. The full-tensor stopping metric is evaluated from factor Gram
%   matrices without forming a dense tensor. The solver requires base MATLAB
%   only.
%
%   Each iteration has four main stages: compute CP moments at the observed
%   entries, apply the scalar AWGN output update, form one pseudo-observation
%   channel for each factor entry, and denoise those channels under a shared
%   Bernoulli-Gaussian component prior. Optional EM updates then adjust the
%   component activities, working rank, and noise variance.

if nargin < 4
    overrides = struct();
end
options = cp_gamp_options(overrides);

validateattributes(observedTensor, {'numeric'}, ...
    {'real', 'nonempty'});
if ~(islogical(observationMask) || isnumeric(observationMask))
    error('cp_gamp:InvalidMask', 'The observation mask must be logical.');
end
if ~isequal(size(observedTensor), size(observationMask))
    error('cp_gamp:InvalidMask', ...
        'The observation tensor and mask must have identical sizes.');
end
if isnumeric(observationMask)
    if any(~isfinite(observationMask(:))) || ...
            any(observationMask(:) ~= 0 & observationMask(:) ~= 1)
        error('cp_gamp:InvalidMask', ...
            'A numeric observation mask may contain only zeros and ones.');
    end
    observationMask = logical(observationMask);
end
validateattributes(maximumRank, {'numeric'}, ...
    {'scalar', 'integer', 'positive', 'finite'});
if options.minimumRank > maximumRank
    error('cp_gamp:InvalidMinimumRank', ...
        'minimumRank cannot exceed maximumRank.');
end

dimensions = size(observedTensor);
numberOfModes = ndims(observedTensor);
[~, largestFactorMode] = max(dimensions);
observedLinearIndices = find(observationMask);
numberOfObservations = numel(observedLinearIndices);
if numberOfObservations == 0
    error('cp_gamp:EmptyMask', 'At least one entry must be observed.');
end
observedValues = double(observedTensor(observedLinearIndices));
if any(~isfinite(observedValues))
    error('cp_gamp:NonfiniteObservation', ...
        'All entries selected by the observation mask must be finite.');
end

% Keep all iterative computations in the observed-entry domain. For mode n,
% selectors{n} maps an M-vector of observed-entry contributions to their
% corresponding I_n factor rows by summation.
subscriptCells = cell(1, numberOfModes);
[subscriptCells{:}] = ind2sub(dimensions, observedLinearIndices);
subscripts = zeros(numberOfObservations, numberOfModes);
selectors = cell(1, numberOfModes);
for mode = 1:numberOfModes
    subscripts(:, mode) = subscriptCells{mode}(:);
    selectors{mode} = sparse(subscripts(:, mode), ...
        1:numberOfObservations, 1, dimensions(mode), numberOfObservations);
end

% Factor means and variances parameterize the approximate input beliefs.
% The separate message means carry the damped state used in contractions.
% Reported runtime starts here; observation indexing and sparse-selector
% construction above are solver setup costs and are intentionally excluded.
startTime = tic;
[factors, factorVariances] = initializeFactors( ...
    dimensions, maximumRank, options);
factorMeansForMessages = cellfun(@(x) zeros(size(x)), ...
    factors, 'UniformOutput', false);

rankValue = maximumRank;
activityProbability = options.activityInitial * ones(rankValue, 1);
noiseVariance = options.noiseVariance;
if isempty(noiseVariance)
    noiseVariance = max(0.1 * var(observedValues, 1), ...
        options.noiseVarianceMin);
end

% Output-channel messages live only at observed entries. Prediction-variance
% damping uses the previous iteration's step to match the internal
% implementation's update order, whereas residual and factor messages use
% the current step.
scaledResidual = zeros(numberOfObservations, 1);
inverseResidualVariance = zeros(numberOfObservations, 1);
previousPredictionVariance = [];
predictionVarianceStep = 1;
relativeChange = inf;

history.relativeChange = nan(options.maxIterations, 1);
history.observedRMSE = nan(options.maxIterations, 1);
history.rank = nan(options.maxIterations, 1);
history.noiseVariance = nan(options.maxIterations, 1);
history.activityMinimum = nan(options.maxIterations, 1);
history.activityMaximum = nan(options.maxIterations, 1);
history.effectivePruneThreshold = nan(options.maxIterations, 1);
history.svdSafeguardRank = nan(options.maxIterations, 1);
history.prunedComponents = zeros(options.maxIterations, 1);
history.elapsedTime = nan(options.maxIterations, 1);

status = 'maximum_iterations';
iteration = 0;

while iteration < options.maxIterations
    iteration = iteration + 1;
    stabilityChange = relativeChange;

    % Run the first pass without damping. stepFilter can gradually increase
    % the configured step from a smaller effective value on early passes.
    if iteration == 1
        messageStep = 1;
    else
        messageStep = options.step;
        if options.stepFilter >= 1
            messageStep = messageStep * iteration / ...
                (iteration + options.stepFilter);
        end
    end

    % Propagate current factor uncertainty through the CP product, but only
    % for entries selected by the observation mask.
    [prediction, predictionVarianceCandidate] = cp_observed_moments( ...
        factors, factorVariances, subscripts);
    predictionVarianceCandidate = max(predictionVarianceCandidate, ...
        options.predictionVarianceMin);
    if options.dampPredictionVariance && ~isempty(previousPredictionVariance)
        predictionVariance = predictionVarianceStep * ...
            predictionVarianceCandidate + ...
            (1 - predictionVarianceStep) * previousPredictionVariance;
    else
        predictionVariance = predictionVarianceCandidate;
    end
    predictionVariance = max(predictionVariance, ...
        options.predictionVarianceMin);
    previousPredictionVariance = predictionVariance;
    predictionVarianceStep = messageStep;

    % Closed-form scalar output update for y = z + w, where the incoming
    % approximation for z is Gaussian and w has variance noiseVariance.
    denominator = predictionVariance + noiseVariance;
    posteriorPrediction = (observedValues .* predictionVariance + ...
        prediction .* noiseVariance) ./ denominator;
    posteriorPredictionVariance = predictionVariance .* noiseVariance ./ denominator;

    scaledResidualCandidate = (posteriorPrediction - prediction) ./ ...
        predictionVariance;
    varianceRatio = posteriorPredictionVariance ./ predictionVariance;
    inverseResidualVarianceCandidate = (1 - min(varianceRatio, ...
        options.residualVarianceRatioMax)) ./ predictionVariance;

    % Damping these messages is important for finite, non-ideal tensors, for
    % which undamped AMP updates can oscillate or diverge.
    scaledResidual = (1 - messageStep) * scaledResidual + ...
        messageStep * scaledResidualCandidate;
    inverseResidualVariance = (1 - messageStep) * ...
        inverseResidualVariance + messageStep * ...
        inverseResidualVarianceCandidate;
    for mode = 1:numberOfModes
        factorMeansForMessages{mode} = ...
            (1 - messageStep) * factorMeansForMessages{mode} + ...
            messageStep * factors{mode};
    end

    % Gather one factor row per observed tensor entry. The second moments
    % include posterior variance and are needed by the variance contractions.
    sampledMeans = cell(1, numberOfModes);
    sampledMeanSquares = cell(1, numberOfModes);
    sampledSecondMoments = cell(1, numberOfModes);
    for mode = 1:numberOfModes
        sampledMeans{mode} = factorMeansForMessages{mode}( ...
            subscripts(:, mode), :);
        sampledMeanSquares{mode} = abs(sampledMeans{mode}).^2;
        sampledSecondMoments{mode} = sampledMeanSquares{mode} + ...
            factorVariances{mode}(subscripts(:, mode), :);
    end

    effectiveMeans = cell(1, numberOfModes);
    effectiveVariances = cell(1, numberOfModes);
    for mode = 1:numberOfModes
        % Products excluding the current mode are the local derivatives of
        % a CP entry with respect to that mode's factor coefficients.
        excludedMean = productExcept(sampledMeans, mode, ...
            numberOfObservations, rankValue);
        excludedMeanSquare = productExcept(sampledMeanSquares, mode, ...
            numberOfObservations, rankValue);
        excludedSecondMoment = productExcept(sampledSecondMoments, mode, ...
            numberOfObservations, rankValue);

        basePrecision = selectors{mode} * ...
            (inverseResidualVariance .* excludedMeanSquare);
        secondMomentPrecision = selectors{mode} * ...
            (inverseResidualVariance .* excludedSecondMoment);
        meanTerm = selectors{mode} * (scaledResidual .* excludedMean);

        effectiveVariance = 1 ./ max(basePrecision, ...
            1 / options.factorVarianceMax);
        effectiveVariance = min(max(effectiveVariance, ...
            options.factorVarianceMin), options.factorVarianceMax);

        % Convert aggregated output messages into scalar pseudo-observations.
        % Mode '1' is the clipped-gain update used by the experiment code;
        % mode '2' is the explicit correction written in the manuscript;
        % mode '0' omits the Onsager-style correction.
        switch options.onsagerMode
            case '1'
                gain = 1 - effectiveVariance .* ...
                    (secondMomentPrecision - basePrecision);
                gain = min(1, max(0, gain));
                effectiveMean = factorMeansForMessages{mode} .* gain + ...
                    effectiveVariance .* meanTerm;
            case '2'
                excludedVariance = excludedSecondMoment - excludedMeanSquare;
                onsagerTerm = selectors{mode} * ...
                    ((scaledResidual.^2 - inverseResidualVariance) .* ...
                    excludedVariance);
                effectiveMean = factorMeansForMessages{mode} + ...
                    effectiveVariance .* meanTerm + ...
                    factorMeansForMessages{mode} .* effectiveVariance .* ...
                    onsagerTerm;
            case '0'
                effectiveMean = factorMeansForMessages{mode} + ...
                    effectiveVariance .* meanTerm;
        end

        effectiveMeans{mode} = effectiveMean;
        effectiveVariances{mode} = effectiveVariance;
    end

    % Save a consistent state so a nonfinite denoising update can be rejected
    % without returning partially updated factor matrices.
    factorsBeforeUpdate = factors;
    variancesBeforeUpdate = factorVariances;
    messageMeansBeforeUpdate = factorMeansForMessages;
    activityBeforeUpdate = activityProbability;

    activitySum = zeros(rankValue, 1);
    for mode = 1:numberOfModes
        % One activity probability is shared by all entries and modes of a
        % CP component. The denoiser still returns entrywise responsibilities.
        priorActivity = repmat(activityProbability.', dimensions(mode), 1);
        [newMean, newVariance, posteriorActivity] = bg_denoise( ...
            effectiveMeans{mode}, effectiveVariances{mode}, priorActivity);

        % The first Gaussian pass keeps the factor moments dense while the
        % output messages are forming. Activity responsibilities are still
        % collected below for the shared EM update.
        if iteration == 1 && options.firstIterationGaussian
            newMean = effectiveMeans{mode} ./ (1 + effectiveVariances{mode});
            newVariance = effectiveVariances{mode} ./ ...
                (1 + effectiveVariances{mode});
        end
        factors{mode} = min(max(newMean, -options.maxAbsFactor), ...
            options.maxAbsFactor);
        factorVariances{mode} = min(max(newVariance, ...
            options.factorVarianceMin), options.factorVarianceMax);
        activitySum = activitySum + sum(posteriorActivity, 1).';
    end
    % This is the EM update for the shared Bernoulli probability of each
    % component, averaged over every factor entry in every mode.
    activityProbability = activitySum / sum(dimensions);
    activityProbability = min(max(activityProbability, options.activityFloor), ...
        options.activityCeiling);

    preliminaryPrediction = observedCpValues(factors, subscripts);
    [effectivePruneThreshold, pruningEligible] = ...
        scheduledPruneThreshold(stabilityChange, options);

    prunedCount = 0;
    safeguardRank = nan;
    % Pruning is delayed until the reconstruction is sufficiently stable.
    % The Bernoulli threshold rises in later convergence stages. The optional
    % SVD rule uses the factor with the most rows as a finite-dimensional
    % safeguard against overly aggressive removal.
    if options.pruneComponents && ...
            iteration >= options.pruneStartIteration && ...
            pruningEligible && ...
            rankValue > options.minimumRank
        active = activityProbability > effectivePruneThreshold;
        targetRank = max(nnz(active), options.minimumRank);
        if options.pruneSvdSafeguard
            safeguardRank = factorSvdRank(factors{largestFactorMode}, ...
                options.pruneSvdRelativeThreshold);
            safeguardRank = max(safeguardRank, options.minimumRank);
            targetRank = max(targetRank, safeguardRank);
        end
        if nnz(active) < targetRank
            [~, order] = sort(activityProbability, 'descend');
            active(order(1:targetRank)) = true;
        end
        if nnz(active) < rankValue
            oldRank = rankValue;
            for mode = 1:numberOfModes
                factors{mode} = factors{mode}(:, active);
                factorVariances{mode} = factorVariances{mode}(:, active);
                factorMeansForMessages{mode} = ...
                    factorMeansForMessages{mode}(:, active);
            end
            activityProbability = activityProbability(active);
            rankValue = nnz(active);
            prunedCount = oldRank - rankValue;
            preliminaryPrediction = observedCpValues(factors, subscripts);
        end
    end

    finiteState = all(isfinite(preliminaryPrediction)) && ...
        all(cellfun(@(x) all(isfinite(x(:))), factors)) && ...
        all(cellfun(@(x) all(isfinite(x(:))), factorVariances));
    if ~finiteState
        % Restore the last finite input state and return a diagnostic status.
        factors = factorsBeforeUpdate;
        factorVariances = variancesBeforeUpdate;
        factorMeansForMessages = messageMeansBeforeUpdate;
        activityProbability = activityBeforeUpdate;
        rankValue = numel(activityProbability);
        preliminaryPrediction = prediction;
        relativeChange = inf;
        status = 'numerical_failure';
    end

    if finiteState
        % The internal synthetic implementation compares consecutive full
        % reconstructions. Compute the same Frobenius relative change from
        % factor Gram matrices so stopping works when returnTensor is false.
        relativeChange = cpRelativeChange(factors, factorsBeforeUpdate);
    end

    if finiteState && options.learnNoise && ...
            iteration >= options.noiseUpdateStartIteration && ...
            stabilityChange <= options.noiseUpdateRelChangeThreshold
        % The reconstruction residual matches the internal implementation. The
        % posterior residual follows the output-posterior moment update.
        switch options.noiseResidual
            case 'reconstruction'
                residualForNoise = observedValues - preliminaryPrediction;
            case 'posterior'
                residualForNoise = observedValues - posteriorPrediction;
        end
        noiseVarianceCandidate = mean(residualForNoise.^2 + ...
            posteriorPredictionVariance);
        noiseVarianceCandidate = max(noiseVarianceCandidate, ...
            options.noiseVarianceMin);
        noiseVariance = options.noiseDamping * noiseVariance + ...
            (1 - options.noiseDamping) * noiseVarianceCandidate;
    end

    % Record diagnostics after pruning, rollback checks, and any noise update
    % so every history row describes the state exposed for that iteration.
    history.relativeChange(iteration) = relativeChange;
    history.observedRMSE(iteration) = sqrt(mean( ...
        (observedValues - preliminaryPrediction).^2));
    history.rank(iteration) = rankValue;
    history.noiseVariance(iteration) = noiseVariance;
    history.activityMinimum(iteration) = min(activityProbability);
    history.activityMaximum(iteration) = max(activityProbability);
    history.effectivePruneThreshold(iteration) = effectivePruneThreshold;
    history.svdSafeguardRank(iteration) = safeguardRank;
    history.prunedComponents(iteration) = prunedCount;
    history.elapsedTime(iteration) = toc(startTime);

    if options.verbose && (iteration == 1 || ...
            mod(iteration, options.verboseEvery) == 0 || prunedCount > 0)
        if pruningEligible
            pruneThresholdText = sprintf('%.2f', effectivePruneThreshold);
        else
            pruneThresholdText = 'off';
        end
        fprintf(['iter=%4d rel=%9.2e obsRMSE=%9.3e rank=%3d ' ...
            'noise=%9.3e activity=[%.3f, %.3f] pruneThr=%s ' ...
            'pruned=%d\n'], ...
            iteration, relativeChange, history.observedRMSE(iteration), ...
            rankValue, noiseVariance, min(activityProbability), ...
            max(activityProbability), pruneThresholdText, prunedCount);
    end

    if ~finiteState
        break
    end
    if iteration >= options.minIterations && ...
            relativeChange < options.tolerance
        status = 'converged';
        break
    end
end

% Trim preallocated histories and assemble the public result structure.
historyNames = fieldnames(history);
for k = 1:numel(historyNames)
    name = historyNames{k};
    history.(name) = history.(name)(1:iteration, :);
end

finalObservedPrediction = observedCpValues(factors, subscripts);
finalSvdRank = factorSvdRank(factors{largestFactorMode}, ...
    options.finalSvdRelativeThreshold);
result = struct();
result.factors = factors;
result.factorVariances = factorVariances;
result.activityProbability = activityProbability;
result.retainedRank = rankValue;
result.estimatedRank = finalSvdRank;
result.estimatedRankFactorMode = largestFactorMode;
result.estimatedRankRelativeThreshold = ...
    options.finalSvdRelativeThreshold;
result.noiseVariance = noiseVariance;
result.observedPrediction = finalObservedPrediction;
result.observedLinearIndices = observedLinearIndices;
result.dimensions = dimensions;
result.initialMaximumRank = maximumRank;
result.iterations = iteration;
result.status = status;
result.history = history;
result.options = options;
if options.returnTensor
    result.tensor = cp_reconstruct(factors);
else
    result.tensor = [];
end
result.elapsedTime = toc(startTime);
end

function [factors, factorVariances] = initializeFactors(dimensions, rankValue, options)
numberOfModes = numel(dimensions);

% A private stream makes seeded solver calls reproducible without changing
% MATLAB's global random stream. An empty seed intentionally uses that stream.
if isempty(options.randomSeed)
    randomStream = RandStream.getGlobalStream();
else
    randomStream = RandStream('mt19937ar', 'Seed', options.randomSeed);
end

if isempty(options.initialFactors)
    % The experiment-compatible default draws every mode independently and
    % then optionally zeros the last mode. User-provided factors take
    % precedence over both this random draw and zeroLastFactor.
    factors = cell(1, numberOfModes);
    for mode = 1:numberOfModes
        factors{mode} = randn(randomStream, dimensions(mode), rankValue);
    end
    if options.zeroLastFactor
        factors{numberOfModes} = zeros(dimensions(numberOfModes), rankValue);
    end
else
    factors = options.initialFactors;
    validateFactorCells(factors, dimensions, rankValue, 'initialFactors');
end

if isempty(options.initialFactorVariances)
    % Initial variances are independent and identical unless a complete cell
    % array is supplied for a warm start or controlled experiment.
    factorVariances = cell(1, numberOfModes);
    for mode = 1:numberOfModes
        factorVariances{mode} = options.initialFactorVariance * ...
            ones(dimensions(mode), rankValue);
    end
else
    factorVariances = options.initialFactorVariances;
    validateFactorCells(factorVariances, dimensions, rankValue, ...
        'initialFactorVariances');
    for mode = 1:numberOfModes
        if any(factorVariances{mode}(:) <= 0)
            error('cp_gamp:InvalidInitialization', ...
                'Every initial factor variance must be positive.');
        end
    end
end
end

function validateFactorCells(values, dimensions, rankValue, optionName)
if ~iscell(values) || numel(values) ~= numel(dimensions)
    error('cp_gamp:InvalidInitialization', ...
        '%s must contain one matrix per tensor mode.', optionName);
end
for mode = 1:numel(dimensions)
    expectedSize = [dimensions(mode), rankValue];
    if ~isnumeric(values{mode}) || ~isreal(values{mode}) || ...
            ~isequal(size(values{mode}), expectedSize) || ...
            any(~isfinite(values{mode}(:)))
        error('cp_gamp:InvalidInitialization', ...
            '%s{%d} must be a finite real matrix of size %d-by-%d.', ...
            optionName, mode, expectedSize(1), expectedSize(2));
    end
end
end

function product = productExcept(values, excludedMode, rowCount, rankValue)
% Multiply mode-wise M-by-R arrays while leaving out one factor mode.
product = ones(rowCount, rankValue);
for mode = 1:numel(values)
    if mode ~= excludedMode
        product = product .* values{mode};
    end
end
end

function values = observedCpValues(factors, subscripts)
% Evaluate CP means directly at M requested entries without densifying.
rowCount = size(subscripts, 1);
rankValue = size(factors{1}, 2);
componentValues = ones(rowCount, rankValue);
for mode = 1:numel(factors)
    componentValues = componentValues .* ...
        factors{mode}(subscripts(:, mode), :);
end
values = sum(componentValues, 2);
end

function relativeChange = cpRelativeChange(currentFactors, previousFactors)
% Evaluate ||Z_current-Z_previous||_F/||Z_previous||_F from CP factors.
previousNormSquared = cpInnerProduct(previousFactors, previousFactors);
if ~isfinite(previousNormSquared) || previousNormSquared <= 0
    relativeChange = inf;
    return
end

currentNormSquared = cpInnerProduct(currentFactors, currentFactors);
crossInnerProduct = cpInnerProduct(currentFactors, previousFactors);
differenceNormSquared = currentNormSquared + previousNormSquared - ...
    2 * crossInnerProduct;
if ~isfinite(differenceNormSquared)
    relativeChange = inf;
    return
end

% Roundoff can make a theoretically nonnegative squared norm slightly
% negative when consecutive reconstructions are nearly identical.
differenceNormSquared = max(differenceNormSquared, 0);
relativeChange = sqrt(differenceNormSquared / previousNormSquared);
end

function value = cpInnerProduct(leftFactors, rightFactors)
% Compute the Frobenius inner product of two CP tensors without densifying.
gramProduct = leftFactors{1}.' * rightFactors{1};
for mode = 2:numel(leftFactors)
    gramProduct = gramProduct .* ...
        (leftFactors{mode}.' * rightFactors{mode});
end
value = sum(gramProduct(:));
end

function [threshold, eligible] = scheduledPruneThreshold(relativeChange, options)
% Enable pruning and raise its cutoff as the reconstruction stabilizes.
threshold = nan;
eligible = false;
for k = 1:numel(options.pruneLateRelChangeThresholds)
    if relativeChange < options.pruneLateRelChangeThresholds(k)
        threshold = options.pruneLateActivityThresholds(k);
        eligible = true;
    end
end
end

function rankEstimate = factorSvdRank(factor, relativeThreshold)
% Count singular values above a fraction of the largest singular value.
singularValues = svd(factor, 'econ');
if isempty(singularValues) || max(singularValues) <= 0
    rankEstimate = 0;
    return
end
rankEstimate = nnz(singularValues > relativeThreshold * max(singularValues));
end
