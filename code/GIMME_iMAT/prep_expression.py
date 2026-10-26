# ===================================
# Gene expression for GIMME and iMAT
# ===================================

"""
Prepares the gene expression used to build the GIMME and iMAT models: the
DepMap expression (log2(TPM+1)) of the Human-GEM v1.4.0 genes in the 1,103
cell lines of the study.

Human-GEM genes are identified by their ENSEMBL id, while DepMap columns are
named 'SYMBOL (Entrez)'. Genes are therefore matched by their Entrez id, which
is read from the annotations of each gene product in the Human-GEM SBML file.
Human-GEM genes without an Entrez id or without expression in DepMap are
discarded. Cell lines of cell_index.txt that are not in the DepMap file are
also discarded.

The script prints the number of Human-GEM genes, how many of them have
expression, the number of cell lines without expression and how many of the
386 gMCS-Net genes are in the output.

Usage:
    python prep_expression.py HumanGEM.xml OmicsExpressionProteinCodingGenesTPMLogp1.csv cell_index.txt genes_index.txt OUTDIR

Inputs:
    HumanGEM.xml - Human-GEM v1.4.0 in SBML format
    OmicsExpressionProteinCodingGenesTPMLogp1.csv - DepMap expression (cell lines x genes)
    cell_index.txt - cell lines of the study
    genes_index.txt - the 386 genes of gMCS-Net (first column, ENSEMBL id)

Output:
    OUTDIR/expr_human1.csv - expression of the Human-GEM genes (rows, ENSEMBL id)
    in the cell lines (columns, in the order of cell_index.txt)
"""

import sys, re, pandas as pd

xml, expr, cells, g386, out = sys.argv[1:6]

# ---- ENSEMBL - Entrez correspondence from the Human-GEM SBML file ----
txt = open(xml, encoding='utf-8').read()
gm = []

for m in re.finditer(r'<fbc:geneProduct [^>]*fbc:id="(ENSG\d+)"(.*?)</fbc:geneProduct>', txt, re.S):
    ez = re.search(r'ncbigene/(\d+)', m.group(2))
    gm.append((m.group(1), ez.group(1) if ez else None))
gm = pd.DataFrame(gm, columns=['ensg', 'entrez'])

# ---- DepMap expression: Entrez id from the 'SYMBOL (Entrez)' column names ----
E = pd.read_csv(expr, index_col=0)
ez_col = {re.search(r'\((\d+)\)$', c).group(1): c for c in E.columns if re.search(r'\((\d+)\)$', c)}
gm['col'] = gm.entrez.map(ez_col)

# ---- cell lines of the study ----
cl = pd.read_csv(cells, header=None)[0].tolist()
missing = [c for c in cl if c not in E.index]
print('Human-GEM genes', len(gm), '| with expression', gm.col.notna().sum(), '| cell lines', len(cl), '| without expression', len(missing))

# ---- Human-GEM genes x cell lines, saved with ENSEMBL ids ----
g = gm[gm.col.notna()]
M = E.loc[[c for c in cl if c in E.index], g.col].T
M.index = g.ensg.values

M.to_csv(out + '/expr_human1.csv')

print('gMCS-Net genes (386) with expression:', pd.read_csv(g386, sep='\t', header=None)[0].isin(M.index).sum())
