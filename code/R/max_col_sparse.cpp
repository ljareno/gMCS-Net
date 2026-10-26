// For each column of a sparse matrix (dgCMatrix from the Matrix package), return the
// 1-based row index of its largest stored (non-zero) entry, or NA if the column is empty.
// Used by thMatrix in AuxFunctions.R to find, for every gMCS, its most expressed gene.
// Compile from R with Rcpp::sourceCpp("max_col_sparse.cpp") (requires Rcpp and RcppEigen).
//
// Args:
//   matSEXP: dgCMatrix [rows x columns]
//
// Returns:
//   Integer vector of length ncol(mat) with the row index of each column's maximum.

// [[Rcpp::depends(RcppEigen)]]
#include <RcppEigen.h>
using namespace Rcpp;

// [[Rcpp::export]]
IntegerVector max_col_sparse(SEXP matSEXP) {
  // Map as Eigen sparse matrix (assumes dgCMatrix from Matrix package)
  Eigen::MappedSparseMatrix<double> mat = Rcpp::as<Eigen::MappedSparseMatrix<double>>(matSEXP);
  
  int ncol = mat.cols();
  IntegerVector maxrow(ncol);
  
  for (int k=0; k<ncol; k++) {
    double maxval = R_NegInf;
    int maxidx = NA_INTEGER;
    
    // Iterate only over the stored entries of column k
    for (Eigen::MappedSparseMatrix<double>::InnerIterator it(mat,k); it; ++it) {
      if (it.value() > maxval || maxidx == NA_INTEGER) {
        maxval = it.value();
        maxidx = it.row() + 1; // R is 1-based
      }
    }
    
    maxrow[k] = maxidx;
  }
  
  return maxrow;
}
