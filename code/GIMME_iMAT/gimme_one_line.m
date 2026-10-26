function [ratio, wt] = gimme_one_line(model, genes, x, g386, pct)
% gimme_one_line - builds the GIMME model of one cell line and simulates the
% knockout of each gMCS-Net gene.
%
% Gene expression is mapped to reactions with mapExpressionToReactions (gene
% rules). GIMME then extracts a cell-line-specific model that minimises the
% use of reactions whose expression is below the pct-th percentile of
% reaction expression, while keeping at least 90 % of the maximal value of
% the objective (biomass). Reactions without expression data (value -1) are
% not used to compute the percentile.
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
%   pct - percentile used as the expression threshold
%
% Outputs:
%   ratio - growth ratio (knockout / wild type) for each of the 386 genes
%   wt - wild-type growth of the cell-line-specific model
%
% Gurobi is selected if no LP solver is set, so the function can run on a
% parallel worker.

global CBT_LP_SOLVER

if isempty(CBT_LP_SOLVER), changeCobraSolver('gurobi', 'all', 0); end

% ---- cell-line-specific model ----
ed.gene = genes; ed.value = x;
rx = mapExpressionToReactions(model, ed);
% Reactions without expression data (-1) are not used for the percentile
tm = GIMME(model, rx, prctile(rx(rx >= 0), pct), 0.9);
s = optimizeCbModel(tm); wt = s.f;

% ---- single-gene knockouts ----
ratio = ones(numel(g386), 1); % a gene absent from the specific model does not affect growth
[gk, ia] = intersect(g386, tm.genes, 'stable');

if ~isempty(gk)
    ratio(ia) = singleGeneDeletion(tm, 'FBA', gk, 0);
end

ratio(isnan(ratio)) = 0; % infeasible knockout = lethal
end
