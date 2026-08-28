function setup_cp_gamp()
%SETUP_CP_GAMP Add the CP-GAMP source directory to the MATLAB path.

repositoryRoot = fileparts(mfilename('fullpath'));
addpath(fullfile(repositoryRoot, 'src'));
fprintf('Added CP-GAMP source directory to the MATLAB path.\n');
end
