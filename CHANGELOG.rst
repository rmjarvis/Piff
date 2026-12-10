Changes from version 1.7 to 1.8
===============================

Dependency Changes
------------------


API Changes
-----------


Output file changes
--------------------


New features
------------

- Added ``BasisPolynomial(solver='pcg')``, a matrix-free conjugate gradient solver with a
  Kronecker-product preconditioner (options ``pcg_tol``, ``pcg_max_iter``,
  ``pcg_precond_nstars``).  It never forms the (nparams*nbasis)^2 normal matrix, so its cost
  scales linearly rather than cubically with the number of basis functions, and it falls back
  to the ``cpp`` solver if it does not converge.  With ``PixelGrid(centered=False)``, the
  stars' design matrices are kept in separable form across the iterations of the fit and
  applied with C++ kernels, which makes the fit much faster and lighter in memory.
- Added ``MAD`` outliers, which reject stars whose reduced chisq is far from the median in
  units of the median absolute deviation.
- Added ``SizeMag`` outliers, which reject stars whose size relative to the PSF model is an
  outlier as a function of magnitude.
- The PixelGrid design matrix is now filled in C++ (same values as before, faster).
- ``PSF.fit`` no longer draws the model to update the Poisson noise when the stars have no
  ``gain``, and ``StarFit.copy`` no longer deep-copies the design matrix.


Bug fixes
---------

