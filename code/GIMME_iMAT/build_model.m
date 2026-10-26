% Builds the reference genome-scale metabolic model used for the GIMME and
% iMAT context-specific models: Human-GEM v1.4.0 constrained to Ham's medium,
% with biomass production as the objective function.
%
% Steps:
%   1. Load Human-GEM v1.4.0 in RAVEN format and convert it to COBRA format
%      with ravenCobraWrapper. The RAVEN .mat file is used instead of the SBML
%      file because readCbModel fails to read the SBML model in MATLAB R2020a.
%      RAVEN is added to the path only for this conversion and removed right
%      after, since it shares function names with the COBRA Toolbox.
%   2. Set the human biomass reaction (biomass_human) as the objective.
%   3. Define Ham's medium as the set of metabolites of the Human-GEM metabolic
%      task "Growth on Ham's media". Exchange reactions are identified as the
%      columns of S with a single non-zero entry. Uptake is allowed (bound of
%      1000) only for exchange reactions of Ham's metabolites in the
%      extracellular compartment [s]; all other uptakes are closed, while
%      secretion is always allowed. The direction of uptake depends on how the
%      exchange reaction is written: for "met ->" uptake is negative flux (lower
%      bound), and for "-> met" uptake is positive flux (upper bound).
%      Metabolite names are matched after removing the compartment suffix
%      (e.g. '[Extracellular]').
%   4. Report how many of Ham's metabolites were found in the model, compute
%      the wild-type growth rate with FBA, and save the model.
%
% Input:
%   input/HumanGEM.mat - Human-GEM v1.4.0 in RAVEN format, available at
%   https://github.com/SysBioChalmers/Human-GEM/tree/v1.4.0/model
%
% Output:
%   model/human1_v140_ham.mat - COBRA model (variable 'model'), used by run_context_models.m
%
% Requirements:
%   - COBRA Toolbox and Gurobi, configured by setup_paths.m
%   - RAVEN Toolbox, whose location is given by the environment variable
%     RAVEN_PATH (needed only for the RAVEN-to-COBRA conversion)

here = fileparts(mfilename('fullpath'));
setup_paths;

% Load Human-GEM and convert it from RAVEN to COBRA format
r = load(fullfile(here, 'input', 'HumanGEM.mat')); fn = fieldnames(r);
rv = genpath(getenv('RAVEN_PATH')); addpath(rv);
model = ravenCobraWrapper(r.(fn{1}));

% RAVEN shares function names with the COBRA Toolbox, so it is removed from the path
rmpath(rv);
fprintf('model: %d rxns, %d mets, %d genes\n', numel(model.rxns), numel(model.mets), numel(model.genes));

% Biomass production as the objective
ib = find(contains(model.rxns, 'biomass_human'));
model = changeObjective(model, model.rxns{ib});

% Ham's medium
% Metabolites of the Human-GEM task "Growth on Ham's media"
ham = {'arginine','histidine','lysine','methionine','phenylalanine','tryptophan','tyrosine','alanine','glycine','serine', ...
       'threonine','aspartate','glutamate','asparagine','glutamine','isoleucine','leucine','proline','valine','cysteine', ...
       'thiamin','hypoxanthine','folate','biotin','pantothenate','choline','inositol','nicotinamide','pyridoxine', ...
       'riboflavin','thymidine','aquacob(III)alamin','lipoic acid','glucose','sulfate','linoleate','linolenate','O2', ...
       'H2O','retinoate','Fe2+','Pi','alpha-tocopherol','gamma-tocopherol'};

% Exchange reactions: columns of S with a single metabolite
exc = find(sum(model.S ~= 0, 1) == 1)';
found = false(size(ham));

for k = exc'
    m = find(model.S(:, k)); s = model.S(m, k);
    % Metabolite name without the compartment suffix (e.g. ' [Extracellular]')
    nm = regexprep(model.metNames{m}, '\s*\[[^\]]*\]$', '');
    isHam = any(strcmp(nm, ham)) && endsWith(model.mets{m}, '[s]');
    if isHam, found(strcmp(nm, ham)) = true; end
    % Uptake is only allowed for Ham's metabolites; secretion is always allowed
    if s < 0
        % met -> : uptake is negative flux
        model.lb(k) = -1000 * isHam; model.ub(k) = 1000;
    else
        % -> met : uptake is positive flux
        model.ub(k) = 1000 * isHam; model.lb(k) = -1000;
    end
end

fprintf('Ham''s metabolites found: %d of %d\n', sum(found), numel(ham));

% Wild-type growth and save
sol = optimizeCbModel(model);

fprintf('wild-type growth in Ham''s medium: %.4f\n', sol.f);

if ~exist(fullfile(here, 'model'), 'dir'), mkdir(fullfile(here, 'model')); end

save(fullfile(here, 'model', 'human1_v140_ham.mat'), 'model');
