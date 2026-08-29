%DEMO_SYNTHETIC Adaptive CP-GAMP on an incomplete noisy synthetic tensor.

exampleDirectory = fileparts(mfilename('fullpath'));
repositoryRoot = fileparts(exampleDirectory);
addpath(fullfile(repositoryRoot, 'src'));

dataSeed = 1;
rng(dataSeed, 'twister');

dimensions = [100, 100, 100];
trueRank = 5;
snrDb = 10;
observationRate = 0.2;

trueFactors = cell(1, numel(dimensions));
for mode = 1:numel(dimensions)
    trueFactors{mode} = randn(dimensions(mode), trueRank);
end
trueTensor = cp_reconstruct(trueFactors);

noiseVariance = var(trueTensor(:), 1) * 10^(-snrDb / 10);
noisyTensor = trueTensor + sqrt(noiseVariance) * randn(dimensions);
observationMask = rand(dimensions) < observationRate;
observedTensor = nan(dimensions);
observedTensor(observationMask) = noisyTensor(observationMask);

maximumRank = max(floor(max(dimensions) / 2), trueRank);
options = cp_gamp_options(struct( ...
    'maxIterations', 1000, ...
    'minIterations', 0, ...
    'tolerance', 3e-4, ...
    'finalSvdRelativeThreshold', 0.1, ... % Set to 0.05 for a 5% cutoff.
    'randomSeed', 1, ...
    'verbose', true, ...
    'verboseEvery', 25));

result = cp_gamp(observedTensor, observationMask, maximumRank, options);
nmseDb = 20 * log10(norm(result.tensor(:) - trueTensor(:)) / ...
    norm(trueTensor(:)));

fprintf('\nFinal status: %s\n', result.status);
fprintf('Iterations: %d\n', result.iterations);
fprintf('Elapsed time (including initialization): %.2f s\n', ...
    result.elapsedTime);
fprintf('Retained components: %d\n', result.retainedRank);
fprintf('SVD-estimated rank (%.0f%% cutoff): %d (true rank: %d)\n', ...
    100 * result.estimatedRankRelativeThreshold, result.estimatedRank, ...
    trueRank);
fprintf('Estimated noise variance: %.4g (true: %.4g)\n', ...
    result.noiseVariance, noiseVariance);
fprintf('Reconstruction NMSE: %.2f dB\n', nmseDb);

figure('Name', 'CP-GAMP synthetic convergence');
yyaxis left
semilogy(result.history.observedRMSE, 'LineWidth', 1.5)
ylabel('Observed-entry RMSE')
yyaxis right
stairs(result.history.rank, 'LineWidth', 1.5)
ylabel('Retained components')
xlabel('Iteration')
grid on
title('Adaptive CP-GAMP')
