% Prepares the MATLAB environment for the GIMME and iMAT scripts: adds
% Gurobi and the COBRA Toolbox to the MATLAB path and selects Gurobi as the
% solver for all problem types (LP, MILP, QP, MIQP) of the COBRA Toolbox.
%
% Gurobi is added from the folder given by the environment variable
% GUROBI_MATLAB, if it is set. The COBRA Toolbox is added from the folder
% given by COBRA_PATH and initialised only if it is not already on the path.
%
% Requirements:
%   - GUROBI_MATLAB: path to the 'matlab' folder of the Gurobi installation
%   - COBRA_PATH: path to the COBRA Toolbox
%   Neither variable is needed if Gurobi and the COBRA Toolbox are already on the MATLAB path.
%
% Called by build_model.m and run_context_models.m.

if ~isempty(getenv('GUROBI_MATLAB')), addpath(getenv('GUROBI_MATLAB')); end

% The COBRA Toolbox is only initialised if it is not already on the path
if ~exist('changeCobraSolver', 'file')
    addpath(getenv('COBRA_PATH')); initCobraToolbox(false);
end

changeCobraSolver('gurobi', 'all', 0);
