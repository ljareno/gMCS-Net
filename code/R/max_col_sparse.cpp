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
