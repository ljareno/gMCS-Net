function [ratio, wt] = imat_one_line(model, genes, x, g386, tl)
% imat_one_line - builds the iMAT model of one cell line and simulates the
% knockout of each gMCS-Net gene.
%
% Gene expression is mapped to reactions with mapExpressionToReactions (gene
% rules). Reactions below the 25th percentile of reaction expression are
% considered lowly expressed and those above the 75th percentile highly
% expressed; reactions without expression data (value -1) are not used to
% compute the percentiles. iMAT solves a MILP, limited to tl seconds, that
% maximises the agreement between the fluxes and these expression levels.
%
% iMAT does not force flux through the biomass reaction, so the extracted
% model could be unable to grow. To avoid this, the lower bound of the
% biomass reaction is set to 10 % of its maximal flux in the reference model
% during the extraction, and set back to 0 in the extracted model, before
% computing the wild-type growth and the knockouts.
%
% The knockout of each gene is simulated with FBA (singleGeneDeletion) on the
% cell-line-specific model. Genes that are not in the specific model do not
% affect growth (ratio 1), and knockouts that make the model infeasible are
% considered lethal (ratio 0).
%
% Inputs:
%   model - reference COBRA model (from build_model.m)
%   genes - gene ids of the expression data (ENSEMBL)
%   x - expression of those genes in the cell line
%   g386 - the 386 genes of gMCS-Net
%   tl - time limit of the MILP, in seconds
%
% Outputs:
%   ratio - growth ratio (knockout / wild type) for each of the 386 genes
%   wt - wild-type growth of the cell-line-specific model
%
% Gurobi is selected if no LP solver is set, so the function can run on a parallel worker.

global CBT_LP_SOLVER

if isempty(CBT_LP_SOLVER), changeCobraSolver('gurobi', 'all', 0); end

% ---- at least 10 % of the maximal biomass flux during the extraction ----
kb = find(model.c ~= 0); ib = model.rxns(kb);
s0 = optimizeCbModel(model); modelI = model; modelI.lb(kb) = 0.1 * s0.f;

% ---- cell-line-specific model ----
ed.gene = genes; ed.value = x;
rx = mapExpressionToReactions(model, ed);
v = rx(rx >= 0); % reactions without expression data (-1) are not used for the percentiles
tm = iMAT(modelI, rx, prctile(v, 25), prctile(v, 75), 1e-8, ib, tempname, tl);

% The biomass constraint is released in the extracted model
tm.lb(strcmp(tm.rxns, ib{1})) = 0;
s = optimizeCbModel(tm); wt = s.f;

% ---- single-gene knockouts ----
ratio = ones(numel(g386), 1); % a gene absent from the specific model does not affect growth
[gk, ia] = intersect(g386, tm.genes, 'stable');

if ~isempty(gk)
    ratio(ia) = singleGeneDeletion(tm, 'FBA', gk, 0);
end

ratio(isnan(ratio)) = 0; % infeasible knockout = lethal
end
