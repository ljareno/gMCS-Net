% Builds a context-specific metabolic model for each of the 1,103 cell lines
% with GIMME or iMAT, and simulates the knockout of each of the 386 genes
% used by gMCS-Net. For every gene and cell line, the result is the growth
% ratio (growth after the knockout / wild-type growth of that cell-line
% model), so that 0 means lethal and 1 means no effect.
%
% Parameters:
%   METHOD - 'gimme' or 'imat' (default 'gimme'). Set it before running, e.g.
%            matlab -batch "METHOD='imat'; run('run_context_models.m')"
%   LINES - optional vector of cell-line indices for a quick test. If given,
%           only those cell lines are run and the wild-type growth and the
%           number of lethal genes (ratio < 0.01) are printed; nothing is saved.
%   PCT - GIMME only: percentile of reaction expression used as the
%         threshold for lowly expressed reactions (25).
%   TL - iMAT only: time limit in seconds of each MILP (300).
%
% Steps:
%   1. Load the reference model (Human-GEM v1.4.0 in Ham's medium), the
%      expression of the Human-GEM genes (the first column of the CSV file is
%      the gene id, the remaining columns are the cell lines) and the list of
%      386 genes.
%   2. Start a pool of 4 parallel workers and select Gurobi on each of them.
%      The workers are configured one at a time, because initialising the
%      COBRA Toolbox in parallel causes conflicts with its git configuration
%      files.
%   3. Run gimme_one_line.m or imat_one_line.m for every cell line in
%      parallel. Cell lines are processed in blocks of 50, and each block is
%      saved in work/<METHOD>_chunks. Blocks that already exist are skipped,
%      so an interrupted run resumes where it stopped.
%   4. Join all blocks and save the results.
%
% Inputs:
%   model/human1_v140_ham.mat - reference model, from build_model.m
%   work/expr_human1.csv - gene expression, from prep_expression.py
%   ../../data/genes_index.txt - the 386 genes of gMCS-Net (first column, ENSEMBL id)
%
% Outputs:
%   results/<METHOD>_ratio.csv - growth ratio, genes x cell lines
%   results/<METHOD>_wt.csv - wild-type growth of each cell-line model
%
% Requirements: COBRA Toolbox, Gurobi (see setup_paths.m) and the Parallel Computing Toolbox.

here = fileparts(mfilename('fullpath'));

% ---- parameters ----
if ~exist('METHOD', 'var'), METHOD = 'gimme'; end
if ~exist('LINES', 'var'), LINES = []; end
PCT = 25; % GIMME: percentile of reaction expression used as threshold
TL = 300; % iMAT: time limit (s) of each MILP
setup_paths;

% ---- data ----
load(fullfile(here, 'model', 'human1_v140_ham.mat'), 'model');
E = readmatrix(fullfile(here, 'work', 'expr_human1.csv'), 'NumHeaderLines', 1, 'OutputType', 'double');
genes = readcell(fullfile(here, 'work', 'expr_human1.csv'), 'Range', 'A2:A100000');
X = E(:, 2:end); % first column is the gene id
hdr = readcell(fullfile(here, 'work', 'expr_human1.csv'), 'Range', '1:1'); lines = hdr(2:end);
g386 = readcell(fullfile(here, '..', '..', 'data', 'genes_index.txt'), 'Delimiter', '\t'); g386 = g386(:, 1);
nL = size(X, 2); nG = numel(g386);

% Function that builds the model of one cell line and returns its knockout ratios
switch METHOD
    case 'gimme', f = @(x) gimme_one_line(model, genes, x, g386, PCT);
    case 'imat', f = @(x) imat_one_line(model, genes, x, g386, TL);
end

% ---- parallel workers ----
if isempty(gcp('nocreate')), parpool(4); end
gp = getenv('GUROBI_MATLAB');

spmd
    % COBRA is initialised on one worker at a time: in parallel they clash on git configuration files
    for w = 1:numlabs
        if labindex == w
            if ~isempty(gp), addpath(gp); end
            changeCobraSolver('gurobi', 'all', 0);
        end
        labBarrier;
    end
end

fprintf('%s | %s\n', datestr(now), METHOD);

% ---- quick test on a few cell lines (results are only printed) ----
if ~isempty(LINES)
    R = nan(nG, numel(LINES)); WT = nan(1, numel(LINES));
    parfor k = 1:numel(LINES)
        [R(:, k), WT(k)] = f(X(:, LINES(k)));
    end
    
    for k = 1:numel(LINES)
        fprintf('%s: WT %.4f, lethal (ratio < 0.01) %d\n', lines{LINES(k)}, WT(k), sum(R(:, k) < 0.01));
    end
    
    return
end

% ---- all cell lines, in blocks of 50 ----
CH = fullfile(here, 'work', [METHOD '_chunks']); if ~exist(CH, 'dir'), mkdir(CH); end
blocks = 1:50:nL;

for b = blocks
    idx = b:min(b + 49, nL);
    fch = fullfile(CH, sprintf('chunk_%04d.mat', b));
    
    % Blocks already saved are skipped, so an interrupted run resumes where it stopped
    if exist(fch, 'file'), continue; end
    t0 = tic;
    R = nan(nG, numel(idx)); WT = nan(1, numel(idx));
    
    parfor k = 1:numel(idx)
        [R(:, k), WT(k)] = f(X(:, idx(k)));
    end
    
    save(fch, 'R', 'WT', 'idx');
    fprintf('%s | cell lines %d-%d done in %.0f s\n', datestr(now), idx(1), idx(end), toc(t0));
end

% ---- join the blocks and save the results ----
R = nan(nG, nL); WT = nan(1, nL);

for b = blocks
    c = load(fullfile(CH, sprintf('chunk_%04d.mat', b))); R(:, c.idx) = c.R; WT(c.idx) = c.WT;
end

if ~exist(fullfile(here, 'results'), 'dir'), mkdir(fullfile(here, 'results')); end

writecell([[{'gene'}, lines]; [g386, num2cell(R)]], fullfile(here, 'results', [METHOD '_ratio.csv']));
writecell([{'cell_line', 'wt_growth'}; [lines', num2cell(WT')]], fullfile(here, 'results', [METHOD '_wt.csv']));
fprintf('%s | done: %d cell-line models without growth\n', datestr(now), sum(isnan(WT) | WT < 1e-6));
