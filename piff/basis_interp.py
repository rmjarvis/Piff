# Copyright (c) 2016 by Mike Jarvis and the other collaborators on GitHub at
# https://github.com/rmjarvis/Piff  All rights reserved.
#
# Piff is free software: Redistribution and use in source and binary forms
# with or without modification, are permitted provided that the following
# conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice, this
#    list of conditions and the disclaimer given in the accompanying LICENSE
#    file.
# 2. Redistributions in binary form must reproduce the above copyright notice,
#    this list of conditions and the disclaimer given in the documentation
#    and/or other materials provided with the distribution.

"""
.. module:: interp
"""

import numpy as np
import scipy.linalg
from scipy.optimize import minimize_scalar
import galsim
import warnings

from .interp import Interp
from .star import Star
from . import _piff
try:
    from ._piff import apply_alpha_batch
except ImportError:  # pragma: no cover  (an extension built without the separable kernels)
    apply_alpha_batch = None
from .config import LoggerWrapper

try: 
    import jax
    from jax import jit
    from jax import numpy as jnp
    from jax import vmap

except ImportError:
    CAN_USE_JAX = False
    # define dummy functions for jax
    def jit(f):
        return f
else:
    CAN_USE_JAX = True
    jax.config.update("jax_enable_x64", True)

# Bellow are implementations of _solve_direct using JAX.
# if jax.config.update("jax_enable_x64", True) it will give the
# same results as the original code in double precision, but will run
# slower, but still faster than the numpy/scipy version.

@jit
def jax_solve(ATA, ATb):
    # Original code:
    # dq = scipy.linalg.solve(ATA, ATb, assume_a='pos', check_finite=False)
    # New code:
    (factor, lower) = (jax.scipy.linalg.cholesky(ATA, overwrite_a=True, lower=False), False)
    dq = jax.scipy.linalg.cho_solve((factor, lower), ATb, overwrite_b=False)
    return dq

@jit
def build_ATA_ATb(alpha, beta, K):
    ATb = (beta[:, jnp.newaxis] * K).flatten()
    tmp1 = alpha[:, :, jnp.newaxis] * K
    ATA = K[jnp.newaxis, :, jnp.newaxis, jnp.newaxis] * tmp1[:, jnp.newaxis, :, :]
    return ATA, ATb

@jit
def vmap_build_ATA_ATb(Ks, alphas, betas):
    # Use vmap to vectorize build_ATA_ATb across the first dimension of Ks, alphas, and betas
    vmapped_build_ATA_ATb = vmap(build_ATA_ATb, in_axes=(0, 0, 0))
    # Get the vectorized results
    ATAs, ATbs = vmapped_build_ATA_ATb(alphas, betas, Ks)
    # Sum the results along the first axis
    ATb = jnp.sum(ATbs, axis=0)
    ATA = jnp.sum(ATAs, axis=0)
    return ATA, ATb


class PCGFallbackNeeded(RuntimeError):
    """Raised by BasisInterp._solve_pcg when it cannot converge and the stars carry a design
    cache instead of an explicit design matrix, so the direct fallback solver cannot be run
    on them directly.  SimplePSF catches it, rebuilds the explicit matrices and retries.
    """
    pass


class BasisInterp(Interp):
    r"""An Interp class that works whenever the interpolating functions are
    linear sums of basis functions.  Does things the "slow way" to be stable to
    degenerate fits to individual stars, instead of fitting to parameter sets
    produced by single stars.

    First time coding this we will assume that each element of the PSF parameter
    vector p is a linear combination of the same set of basis functions across the
    focal plane,

    .. math::

        p_i = \sum_{j} q_{ij} K_j(u,v,other stellar params).

    The property degenerate_points is set to True to indicate that this interpolator
    uses the alpha/beta quadratic form of chisq for each sample, rather than assuming
    that a best-fit parameter vector is available at every sample.

    Internally we'll store the interpolation coefficients in a 2d array of dimensions
    (nparams, nbases)

    Note: This is an abstract base class.  The concrete class you probably want to use
    is BasisPolynomial.
    """
    _type_name = None

    def __init__(self):
        self.degenerate_points = True  # This Interpolator uses chisq quadratic forms
        self.solver = "scipy"  # The default.  May be overridden by subclasses.
        self.pcg_tol = 1.e-12  # Defaults for the "pcg" solver.  May be overridden by subclasses.
        self.pcg_max_iter = 500
        self.pcg_precond_nstars = 50
        self.q = None
        self.set_num(None)

    def initialize(self, stars, logger=None, transform_params=None, reconstruct_params=None):
        """Initialize both the interpolator to some state prefatory to any solve iterations and
        initialize the stars for use with this interpolator.

        This class will initialize everything to have constant PSF parameter vector taken
        from the first Star in the list.

        :param stars:       A list of Star instances to use to initialize.
        :param logger:      A logger object for logging debug info. [default: None]
        :param transform_params:    Optional function converting model parameters to fitting
                                    coordinates. [default: None, meaning identity]
        :param reconstruct_params:  Optional function converting fitting coordinates back to
                                    model parameters. Pass it again when interpolating.
                                    [default: None, meaning identity]

        :returns:           A new list of Stars which have their parameters initialized.
        """
        params = [s.fit.get_params(self._num) for s in stars if not s.is_flagged]
        if len(params) == 0:
            raise RuntimeError("All stars are flagged.  Cannot initialize BasisPolynomial.")
        self._transformed_params = transform_params is not None
        if transform_params is not None:
            params = [transform_params(p) for p in params]
        c = np.mean(params, axis=0)
        self.q = c[:,np.newaxis] * self.constant(1.)[np.newaxis,:]
        stars = self.interpolateList(stars, reconstruct_params=reconstruct_params)
        return stars

    def basis(self, star):
        """Return 1d array of polynomial basis values for this star

        :param star:   A Star instance

        :returns:      1d numpy array with values of u^i v^j for 0<i+j<=order
        """
        raise NotImplementedError("Cannot call `basis` for abstract base class BasisInterp. "
                                  "You probably want to use BasisPolynomial.")

    def constant(self, value=1.):
        """Return 1d array of coefficients that represent a polynomial with constant value.

        :param value:  The value to use as the constant term.  [default: 1.]

        :returns:      1d numpy array with values of u^i v^j for 0<i+j<=order
        """
        raise NotImplementedError("Cannot call `constant` for abstract base class BasisInterp. "
                                  "You probably want to use BasisPolynomial.")

    def solve(self, stars, logger=None, transform_params=None, chisq_func=None):
        """Solve for the interpolation coefficients given some data.
        The StarFit element of each Star in the list is assumed to hold valid
        alpha and beta members specifying depending of chisq on differential
        changes in the fitting coordinates used during initialize().

        :param stars:       A list of Star instances to interpolate between
        :param logger:      A logger object for logging debug info. [default: None]
        :param transform_params: Optional function converting model parameters to fitting
                                 coordinates. [default: None, meaning identity]
        :param chisq_func:  Optional callback taking this interpolator and returning the
                            rendered chi-squared at its current coefficients. If supplied,
                            minimize it along the proposed update, including both endpoints.
                            The callback may return infinity for invalid fits. [default: None]
        """
        logger = LoggerWrapper(logger)
        if self.q is None:
            raise RuntimeError("Attempt to solve() before initialize() of BasisInterp")
        if chisq_func is not None:
            old_q = self.q.copy()
            old_chisq = chisq_func(self)

        # The inputs to this function are for each star i the design equation is
        #
        #   A_i p = b_i
        #
        # The parameters at each stars location are modeled as
        #
        #   p_i = q . K_i(u_i,v_i,...)
        #
        # where K is the basis vector for the particular location of this star and q is
        # our 2d array of fitting parameters.  There is a row in q for each element of p,
        # and a column in q for each element in K.
        #
        # Each star then gives us nparam equations, which become rows of our full design matrix.
        # Consider the first equation for one star:
        #
        #   A[0,:] p = b[0]
        #   A[0,:] q K = b[0]
        #
        # Each element in the A[0,:]T KT outer product is the coefficient of a single element q_mn.
        # So we can rewrite this as
        #
        #   (A[0,:,np.newaxis] * K[np.newaxis,:]).flatten() * q.flatten() = b[0]
        #
        # Thus, the equation we want for our big design matrix has rows with
        #
        #   (A_i[j,:,np.newaxis] * K_i[np.newaxis,:]).flatten()
        #
        # and the b vector has elements
        #
        #   b_i[j]
        #
        # Now, the typical usage of this class is such that the size of A is
        #
        #   (nstars * npixels x nparam * nbasis)
        #
        # Typical numbers are:
        #
        #   nstars ~ 100
        #   npixels ~ 500
        #   nparam ~ 400
        #   nbasis ~ 6
        #
        # So the size of A is ~ 50,000 x 2,400, which for double precision is about 1 GB.
        # Considering that a particular CCD in a dense field might have up to 10 times this many
        # stars, this is a very steep memory demand for this function.
        #
        # Therefore, we make the default behavior be to construct AT A and solve AT A dq = AT b.
        # But we have an option to use QR decomposition of A instead, which may have stability
        # advantages, since the condition of AT A is the square of the condition of A, so the
        # QR method often has fewer numerical problems than the direct method for large matrices.
        # It just requires a lot of memory.

        if self.solver == "qr":
            self._solve_qr(stars, logger)
        elif self.solver == "pcg":
            self._solve_pcg(stars, logger)
        else:
            self._solve_direct(stars, logger)

        if chisq_func is not None:
            self._line_search(old_q, old_chisq, chisq_func)

    def _line_search(self, old_q, old_chisq, chisq_func):
        proposal = self.q.copy()

        # Do a line search for a fraction from [0,1] of the current proposal using the
        # provided callback to compute chisq.
        def line_chisq(fraction):
            self.q = (1-fraction)*old_q + fraction*proposal
            return chisq_func(self)

        optimum = minimize_scalar(line_chisq, bounds=(0., 1.), method='bounded')
        # scipy's minimize_scalar doesn't check the end points, so check fraction=0,1 explicitly
        # to find the best chisq value.
        fraction, chisq = 0., old_chisq
        full_chisq = line_chisq(1.)
        if full_chisq < chisq:
            fraction, chisq = 1., full_chisq
        if optimum.fun < chisq:
            fraction = optimum.x
        self.q = (1-fraction)*old_q + fraction*proposal

    def _solve_qr(self, stars, logger):
        """The implementation of solve() when use_qr = True.
        """
        self._check_explicit_design(stars, 'qr')

        # First, build up one chunk for each star.  We'll stack them later.
        A_chunks = []
        b_chunks = []
        for s in stars:
            # Get the basis function values at this star
            K = self.basis(s)
            b_chunks.append(s.fit.b)
            A_chunks.append((s.fit.A[:,:,np.newaxis] * K[np.newaxis,:]).reshape(
                    s.fit.A.shape[0], s.fit.A.shape[1] * len(K)))

        # Now stack the chunks into a single A and b.
        A = np.vstack(A_chunks)
        b = np.concatenate(b_chunks)

        if len(stars) < len(K) or A.shape[0] < A.shape[1]:
            raise RuntimeError("Too few constraints for solution. (Probably too few stars)")

        # Note: The following snippet is the straightforward way to do this using the
        #       scipy qr function.  However, it generates the full Q matrix, which is slow.
        #       Using the lapack functions directly is slightly more obfuscated, but faster.
        #Q,R = scipy.linalg.qr(A, mode='economic', overwrite_a=True)
        #dq = Q.T.dot(b)
        #dq = scipy.linalg.solve_triangular(R, dq, overwrite_b=True, check_finite=False)

        # This computes A -> Q R, where QR are stored in a single matrix along with an
        # ancillary tau matrix that helps define the Householder matrices used to build
        # the real Q.
        QR, tau, work, info = scipy.linalg.lapack.dgeqrf(A)
        m = A.shape[1]

        # Check the diagonal values of the R matrix.  The following calculation isn't a
        # real condition number, since the regular QR decomposition isn't actually rank
        # revealing.  However, we only get problems with the normal QR decomposition if
        # this number is very small, in which case we should switch to a QRP decomposition.
        abs_Rdiag = np.abs(np.diag(QR))
        cond = np.min(abs_Rdiag) / np.max(abs_Rdiag)
        if cond < 1.e-12:
            # Note: this calculation is much slower, but it is safe to use even for
            # singular inputs, so it will always produce a valid answer.
            logger.verbose('Nominal condition is %s (min, max = %s, %s)', cond,
                           np.min(abs_Rdiag), np.max(abs_Rdiag))
            logger.verbose('Switching to QRP solution')
            QR, P, tau, work, info = scipy.linalg.lapack.dgeqp3(A, overwrite_a=True)
            P[:] -= 1  # Switch to python 0-based indexing.
            abs_Rdiag = np.abs(np.diag(QR))
            cond = np.min(abs_Rdiag) / np.max(abs_Rdiag)
            logger.verbose('Condition for QRP is %s (min, max = %s, %s)', cond,
                           np.min(abs_Rdiag), np.max(abs_Rdiag))
            # Skip any rows of R that have essentially 0 on the diagonal.
            k = np.sum(abs_Rdiag > 1.e-15 * np.max(abs_Rdiag))
            logger.debug('k = %d, m = %d',k,m)
        else:
            P = None
            k = m

        # The next steps are the same regardless of whether we pivoted or not.
        # This computes y = Q.T b
        dq, work, info = scipy.linalg.lapack.dormqr('L', 'T', QR, tau, b, work)
        # Cut dq down to the first m elements, since it is still the size of b here.
        dq = dq[:m]
        # Solve R dq = y (in place)
        scipy.linalg.lapack.dtrtrs(QR[:k,:k], dq[:k], overwrite_b=True)

        if P is not None:
            # Apply the permuation if we have one.
            dq1 = dq
            dq1[k:m] = 0.
            dq = np.empty(m)
            dq[P] = dq1[:m]

        logger.debug('...finished solution')
        # Reshape dq back into a 2d array and add it to the current solution.
        self.q += dq.reshape(self.q.shape)

    def _solve_direct(self, stars, logger):
        if self.solver == "cpp":
            self._solve_direct_cpp(stars, logger)
        else:
            self._solve_direct_python(stars, logger)

    @staticmethod
    def _check_explicit_design(stars, solver):
        if any(s.fit.A is None for s in stars):
            raise ValueError("The %s solver needs the explicit design matrices.  It cannot be "
                             "used with PixelGrid(cache_design=True)." % solver)

    def _solve_direct_cpp(self, stars, logger):
        """The implementation in C++ of solve() when use_qr = False.
        """
        self._check_explicit_design(stars, 'cpp')

        Ks = []
        As = []
        bs = []
        for s in stars:
            # Get the basis function values at this star
            K = self.basis(s)
            Ks.append(K)
            As.append(s.fit.A)
            bs.append(s.fit.b)
        dq = _piff._solve_direct_cpp(bs, As, Ks)
        self.q += dq.reshape(self.q.shape)

    def _solve_direct_python(self, stars, logger):
        """The implementation in python of solve() when use_qr = False.
        """

        # Build ATA and ATb by accumulating the chunks for each star as we go.
        nq = np.prod(self.q.shape)
        ATA = np.zeros((nq, nq), dtype=float)
        ATb = np.zeros(nq, dtype=float)

        if self.solver == "jax":
            Ks = []
            alphas = []
            betas = []
            for s in stars:
                # Get the basis function values at this star
                K = self.basis(s)
                Ks.append(K)
                alphas.append(s.fit.alpha)
                betas.append(s.fit.beta)
            alphas = np.array(alphas).reshape((len(alphas), alphas[0].shape[0], alphas[0].shape[1]))
            betas = np.array(betas).reshape((len(betas), betas[0].shape[0]))
            Ks = np.array(Ks).reshape((len(Ks), Ks[0].shape[0]))
            ATA, ATb = vmap_build_ATA_ATb(Ks, alphas, betas)
            ATA = ATA.reshape(nq,nq)
        else:
            for s in stars:
                # Get the basis function values at this star
                K = self.basis(s)
                # Sum contributions into ATA, ATb

                if True:
                    alpha = s.fit.alpha
                    beta = s.fit.beta
                    ATb += (beta[:,np.newaxis] * K).flatten()
                    tmp1 = alpha[:,:,np.newaxis] * K
                    tmp2 = K[np.newaxis,:,np.newaxis,np.newaxis] * tmp1[:,np.newaxis,:,:]
                    ATA += tmp2.reshape(nq,nq)
                else:  # pragma: no cover
                    # This is equivalent, but slower.
                    # It is here to make more explicit the connection between this calculation
                    # and the corresponding part of the QR code above.
                    A1 = (s.fit.A[:,:,np.newaxis] * K[np.newaxis,:]).reshape(
                            s.fit.A.shape[0], s.fit.A.shape[1] * len(K))
                    ATb += A1.T.dot(s.fit.b)
                    ATA += A1.T.dot(A1)

        logger.verbose('Beginning solution of matrix size %s',ATA.shape)
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                # Note: It is usually ok to assume positive definite.  It is pretty rare that
                # assuming just 'sym' instead (which does an LDL decomposition rather than
                # Cholesky) would help.  If this fails, the matrix is usually high enough
                # condition that it is functionally singular, and switching to SVD is warranted.
                if self.solver == "jax":
                    dq = jax_solve(ATA, ATb)
                else:
                    dq = scipy.linalg.solve(ATA, ATb, assume_a='pos', check_finite=False)

            if len(w) > 0:
                # scipy likes to warn about high condition.  They aren't actually a problem
                # though, and in practice, we found in DES data that switching to SVD whenever
                # scipy thought the condition was high led to a significant increase in the mean
                # size rediduals.  We don't have a unit test that would catch this, so be careful
                # about changing the behavior of this part of the code!  For now, we just go to
                # the svd solution when ATA is fully singular.
                logger.verbose(w[0].message)
                logger.debug('norm(ATA dq - ATb) = %s',scipy.linalg.norm(ATA.dot(dq) - ATb))
                logger.debug('norm(dq) = %s',scipy.linalg.norm(dq))

        except (np.linalg.LinAlgError, scipy.linalg.LinAlgError) as e:
            logger.verbose('Caught %s',str(e))
            logger.verbose('Switching to svd solution')
            Sd,U = scipy.linalg.eigh(ATA)
            nsvd = np.sum(np.abs(Sd) > 1.e-15 * np.abs(Sd[-1]))
            logger.verbose('2-condition is %e',np.abs(Sd[-1]/Sd[0]))
            logger.verbose('nsvd = %d of %d',nsvd,len(Sd))
            # Note: unlike scipy.linalg.svd, the Sd here is in *ascending* order, not descending.
            Sd[-nsvd:] = 1./Sd[-nsvd:]
            Sd[:-nsvd] = 0.
            S = np.diag(Sd)
            dq = U.dot(S.dot(U.T.dot(ATb)))
            logger.verbose('norm(ATA dq - ATb) = %s',scipy.linalg.norm(ATA.dot(dq) - ATb))
            logger.verbose('norm(dq) = %s',scipy.linalg.norm(dq))
            logger.verbose('norm(q) = %s',scipy.linalg.norm(self.q))

        logger.debug('...finished solution')
        # Reshape dq back into a 2d array and add it to the current solution.
        self.q += dq.reshape(self.q.shape)

    # Above this many bytes, _solve_pcg does not keep the per-star alpha matrices in memory
    # and instead applies A_i^T (A_i x) directly (about 2x slower per CG iteration).
    pcg_alpha_memory_budget = 5.e8

    def _solve_pcg(self, stars, logger):
        r"""The implementation of solve() when solver == 'pcg'.

        The normal matrix of the full problem is a sum of Kronecker products,

        .. math::

            A^T A = \sum_i \alpha_i \otimes K_i K_i^T,
            \quad \alpha_i = A_i^T A_i,

        of size (nparam * nbasis)^2.  Factoring it directly costs O((nparam*nbasis)^3), which
        dominates the whole PSF fit for large grids and high polynomial orders.  Here we
        never form it.  Writing the update as a matrix Q of shape (nparam, nbasis) so that
        the parameter update at star i is Q K_i, the normal operator is

            Q -> sum_i alpha_i Q K_i K_i^T,

        which costs O(nstars * nparam^2) to apply.  We solve with the conjugate gradient
        method, preconditioned by the single Kronecker product

            M = alpha_bar (x) G,  alpha_bar = sum_i alpha_i / sum_i tr(alpha_i),
            G = sum_i tr(alpha_i) K_i K_i^T,

        which is exact when all stars have the same alpha_i (up to scale) and whose inverse
        only needs one Cholesky factorization of the nparam x nparam matrix alpha_bar.
        In practice we first change variables to K_i -> L^{-1} K_i with G = L L^T, which
        makes G the identity, absorbs the (potentially enormous) dynamic range of the
        polynomial basis values, and turns the preconditioner into alpha_bar (x) I.

        Stars fit with PixelGrid(cache_design='separable') carry neither A nor alpha_i, only
        the separable factors of A_i (cf. SeparablePixelGridDesignCache).  For those the
        operator is applied directly from the factors (apply_alpha_batch), and alpha_bar is
        estimated from a subset of pcg_precond_nstars stars (it is only a preconditioner).

        If CG does not converge within pcg_max_iter iterations (e.g. a singular system),
        we fall back to the direct C++ solver so that the result is never worse than before.
        """
        tol = self.pcg_tol
        max_iter = self.pcg_max_iter
        self.last_cg_iterations = 0
        self.last_cg_residual = np.nan
        self.last_pcg_fallback = False

        Ks = []
        As = []
        bs = []
        # Stars fit with PixelGrid(cache_design=True) carry no A, b but a design cache with
        # alpha0 = A^T A / flux^2 (cf. PixelGridDesignCache).  For those we use
        # alpha_i = flux^2 alpha0_i directly, and never form an explicit A.
        caches = []     # (alpha0, flux^2) for stars with a dense design cache
        sep_idx = []    # indices of the stars with a separable design cache
        for s in stars:
            Ks.append(self.basis(s))
            cache = s.fit.design_cache
            if s.fit.A is None and cache is not None:
                if getattr(cache, 'design', None) is not None:
                    sep_idx.append(len(caches))
                    caches.append(None)
                else:
                    caches.append((cache.alpha0, float(s.fit.flux)**2))
                As.append(None)
                bs.append(None)
            else:
                caches.append(None)
                As.append(s.fit.A)
                bs.append(s.fit.b)
        ncached = sum(c is not None for c in caches) + len(sep_idx)
        Ks = np.array(Ks, dtype=float)
        nstars, nbasis = Ks.shape
        nparam = self.q.shape[0]

        # alpha_i = A_i^T A_i and beta_i = A_i^T b_i for each star.
        # Keep the alpha_i if they fit in memory (fast batched matvec); otherwise apply
        # A_i^T (A_i x) on the fly.
        store_alpha = (ncached == 0 and
                       nstars * nparam * nparam * 8 <= self.pcg_alpha_memory_budget)
        alphas = np.empty((nstars, nparam, nparam)) if store_alpha else None
        alpha_bar = np.zeros((nparam, nparam))
        alpha_bar_wsum = 0.   # sum of the weights of the stars that went into alpha_bar
        betas = np.empty((nstars, nparam))
        weights = np.empty(nstars)
        tmp = np.empty((nparam, nparam)) if ncached else None
        # Separable caches: the operator is applied from the factors (below), and alpha_bar
        # only gets a subset of them (forming each alpha0 is as expensive as the dense cache).
        sep_designs = [stars[i].fit.design_cache.design for i in sep_idx]
        sep_scales = np.array([float(stars[i].fit.flux)**2 for i in sep_idx])
        nsub = self.pcg_precond_nstars
        if nsub is None or nsub >= len(sep_idx):
            sep_sub = set(sep_idx)
        else:
            # Prefer the stars whose alpha0 is already computed (from an earlier iteration;
            # the cache keeps it), then fill up with evenly spaced ones.
            sep_sub = set(i for i in sep_idx if stars[i].fit.design_cache.has_alpha0)
            if len(sep_sub) > nsub:
                sep_sub = set(sorted(sep_sub)[:nsub])
            others = [i for i in sep_idx if i not in sep_sub]
            nmore = nsub - len(sep_sub)
            if nmore > 0 and others:
                pick = np.unique(np.linspace(0, len(others)-1, nmore).round().astype(int))
                sep_sub.update(others[j] for j in pick)
        for i, (A, b) in enumerate(zip(As, bs)):
            if A is None:
                cache = stars[i].fit.design_cache
                f2 = float(stars[i].fit.flux)**2
                weights[i] = f2 * cache.trace0
                betas[i] = stars[i].fit.beta
                if caches[i] is not None:
                    np.multiply(caches[i][0], f2, out=tmp)
                    alpha_bar += tmp
                    alpha_bar_wsum += weights[i]
                elif i in sep_sub:
                    # Only the lower triangle is needed: cho_factor(lower=True) below.
                    np.multiply(cache.alpha0_lower(), f2, out=tmp)
                    alpha_bar += tmp
                    alpha_bar_wsum += weights[i]
                continue
            alpha = A.T.dot(A)
            if store_alpha:
                alphas[i] = alpha
            alpha_bar += alpha
            weights[i] = np.trace(alpha)
            alpha_bar_wsum += weights[i]
            betas[i] = A.T.dot(b)
        del tmp
        logger.debug('pcg: nstars=%d nparam=%d nbasis=%d store_alpha=%s ncached=%d '
                     'nseparable=%d (%d in the preconditioner)',
                     nstars, nparam, nbasis, store_alpha, ncached, len(sep_idx), len(sep_sub))

        try:
            # Whiten the basis: G = sum_i w_i K_i K_i^T = L L^T, kappa_i = L^-1 K_i.
            # Scale G to unit diagonal before the Cholesky, since the raw polynomial values
            # can span many orders of magnitude (e.g. x^4 for x in pixels).
            G = (Ks * weights[:, np.newaxis]).T.dot(Ks)
            d = np.sqrt(np.diag(G))
            if not np.all(d > 0):
                raise np.linalg.LinAlgError("Degenerate basis in pcg solver")
            L = np.linalg.cholesky(G / d[:, np.newaxis] / d[np.newaxis, :]) * d[:, np.newaxis]
            kappa = scipy.linalg.solve_triangular(L, Ks.T, lower=True, check_finite=False).T

            # Preconditioner: alpha_bar (x) I in the whitened coordinates.
            alpha_bar /= alpha_bar_wsum
            alpha_bar.flat[::nparam+1] += 1.e-12 * np.trace(alpha_bar) / nparam
            cf = scipy.linalg.cho_factor(alpha_bar, lower=True, check_finite=False)
        except (np.linalg.LinAlgError, scipy.linalg.LinAlgError, ValueError) as e:
            self.last_pcg_fallback = True
            if ncached:
                raise PCGFallbackNeeded('pcg solver: %s.' % e)
            logger.warning('pcg solver: %s.  Falling back to direct solver.', e)
            self._solve_direct_cpp(stars, logger)
            return

        def apply(Q):
            # Q -> sum_i alpha_i Q kappa_i kappa_i^T
            Y = Q.dot(kappa.T)  # (nparam, nstars); column i is Q kappa_i
            if store_alpha:
                Z = np.matmul(alphas, Y.T[:, :, np.newaxis])[:, :, 0].T
            elif ncached:
                YT = np.ascontiguousarray(Y.T)  # (nstars, nparam)
                ZT = np.empty_like(YT)
                if len(sep_idx) == nstars:
                    ZT = apply_alpha_batch(sep_designs, sep_scales, YT)
                elif sep_idx:
                    ZT[sep_idx] = apply_alpha_batch(sep_designs, sep_scales, YT[sep_idx])
                for i, A in enumerate(As):
                    if caches[i] is not None:
                        alpha0, f2 = caches[i]
                        np.dot(alpha0, YT[i], out=ZT[i])
                        ZT[i] *= f2
                    elif A is not None:
                        ZT[i] = A.T.dot(A.dot(YT[i]))
                return ZT.T.dot(kappa)
            else:
                Z = np.empty_like(Y)
                for i, A in enumerate(As):
                    Z[:, i] = A.T.dot(A.dot(Y[:, i]))
            return Z.dot(kappa)

        def precondition(Rm):
            return scipy.linalg.cho_solve(cf, Rm, check_finite=False)

        # Right-hand side in whitened coordinates, and the standard PCG iteration.
        R = betas.T.dot(kappa)
        norm_R = np.linalg.norm(R)
        if norm_R == 0.:
            logger.debug('pcg: zero right-hand side, no update')
            return
        X = np.zeros_like(R)
        r = R.copy()
        z = precondition(r)
        p = z.copy()
        rz = np.vdot(r, z)
        converged = False
        for it in range(1, max_iter+1):
            Ap = apply(p)
            pAp = np.vdot(p, Ap)
            if not np.isfinite(pAp) or pAp <= 0.:
                break
            a = rz / pAp
            X += a * p
            r -= a * Ap
            res = np.linalg.norm(r) / norm_R
            self.last_cg_iterations = it
            self.last_cg_residual = res
            if res < tol:
                converged = True
                break
            z = precondition(r)
            rz_new = np.vdot(r, z)
            if not np.isfinite(rz_new) or rz_new <= 0.:
                break
            p = z + (rz_new / rz) * p
            rz = rz_new

        if not converged:
            self.last_pcg_fallback = True
            if ncached:
                raise PCGFallbackNeeded(
                    'pcg solver did not converge in %d iterations (residual %.2e).' % (
                        self.last_cg_iterations, self.last_cg_residual))
            logger.warning('pcg solver did not converge in %d iterations (residual %.2e).  '
                           'Falling back to direct solver.',
                           self.last_cg_iterations, self.last_cg_residual)
            self._solve_direct_cpp(stars, logger)
            return

        logger.verbose('pcg converged in %d iterations, relative residual %.2e',
                       self.last_cg_iterations, self.last_cg_residual)
        # Undo the whitening: X = Q L  =>  Q = X L^-1.
        dq = scipy.linalg.solve_triangular(L, X.T, lower=True, trans='T', check_finite=False).T
        logger.debug('...finished solution')
        self.q += dq

    def interpolate(self, star, logger=None, inplace=False, reconstruct_params=None):
        """Perform the interpolation to find the interpolated parameter vector at some position.

        :param star:        A Star instance to which one wants to interpolate
        :param logger:      A logger object for logging debug info. [default: None]
        :param inplace:     Whether to update the parameters in place, in which case the
                            returned star is the same object as the input star. [default: False]
        :param reconstruct_params:  Optional function converting fitting coordinates to full
                                    model parameters. Used for solutions initialized with
                                    transform_params; full-coordinate solutions are unchanged.
                                    [default: None, meaning identity]

        :returns: a Star instance holding the interpolated parameters
        """
        if self.q is None:
            raise RuntimeError("Attempt to interpolate() before initialize() of BasisInterp")

        K = self.basis(star)
        p = np.dot(self.q,K)
        # Be careful not to apply the reconstruct function if the parameters weren't transformed.
        # Current code will always supply paired transform_params and reconstruct_params
        # functions. But old files may not have done the transformation, and so still keep all
        # the original parameters.
        # In that case, self._transformed_params is False, even in cases where reconstruct_params
        # is not None. This means we shouldn't call reconstruct_params here.
        if self._transformed_params and reconstruct_params is not None:
            p = reconstruct_params(p)
        if inplace:
            star.fit.updateParams(p, num=self._num)
        else:
            star = Star(star.data, star.fit.newParams(p, num=self._num))
        return star


class BasisPolynomial(BasisInterp):
    """A version of the Polynomial interpolator that works with BasisModels and can use the
    quadratic form of the chisq information it calculates.  It works better than the regular
    Polynomial interpolator when there is missing or degenerate information.

    The order is the highest power of a key to be used.  This can be the same for all keys
    or you may provide a list of separate order values to be used for each key.  (e.g. you
    may want to use 2nd order in the positions, but only 1st order in the color).

    All combinations of powers of keys that have total order <= max_order are used.
    The maximum order is normally the maximum order of any given key's order, but you may
    specify a larger value.  (e.g. to use 1, x, y, xy, you would specify order=1, max_order=2.)

    There are several options for what code to use for doing the linear algebra, controlled
    by the ``solver`` parameter, which can take one of the following values:

    1. "scipy" uses regular numpy array functionality to build the matrices, and then uses
       ``scipy.linalg.solve`` to find the solution.  It starts by assuming the matrix
       is positive definite, and it falls back to an SVD solution when that is not the case.
    2. "qr" will also use numpy to build the matrices, but then it uses QR decomposition
       for the solution rather than the more direct least squares solution.
       QR decomposition requires more memory than the default and is somewhat slower
       (nearly a factor of 2); however, it is significantly less susceptible to
       numerical errors from high condition matrices.
    3. "jax" uses the JAX module for building and solving the linear algebra equations
       rather than numpy/scipy. It should be equivalent in its results to the "scipy" option,
       but it may be faster if a multi-core cpu or gpu is available.
    4. "cpp" uses the Eigen linear algebra package in C++ to build and solve the linear
       algebra equations rather than numpy/scipy.  On a single core cpu (and more), it
       will be faster than default "scipy" solver if the number of training stars is more
       than ~30. With a Piff config using `PixelGrid` with ``size=25`` and ``interp="Lanczos(11)"``
       and a second order polynomial for interpolation, and running on ~O(100) PSFs reserved
       stars on a 4GB single core CPU, "cpp" solver is 60% faster than "scipy" solver.
    5. "pcg" never builds the full (nparams*nbasis)^2 normal matrix.  It exploits the fact
       that this matrix is a sum of Kronecker products (one per star) and solves the normal
       equations iteratively with a Kronecker-preconditioned conjugate gradient method.
       Its cost scales linearly with the number of basis functions instead of cubically, so
       it is most useful for large PixelGrid models and high polynomial orders (e.g. a 25x25
       grid with a 4th order polynomial, where the direct solvers would need to factor a
       ~15000 x 15000 matrix).  The result agrees with the direct solvers to about
       ``pcg_tol`` in relative residual (default 1e-12).  If the iteration does not converge
       (e.g. for a singular system), it falls back to the "cpp" solver.

    Use type name "BasisPolynomial" in a config field to use this interpolant.

    :param order:       The order to use for each key.  Can be a single value (applied to all
                        keys) or an array matching number of keys.
    :param keys:        List of keys for properties that will be used as the polynomial arguments.
                        [default: ('u','v')]
    :param max_order:   The maximum total order to use for cross terms between keys.
                        [default: None, which uses the maximum value of any individual key's order]
                        If this is an integer, it applies to all pairs, but you may also specify
                        a dict mapping pairs of keys to an integer.  E.g. {('u','v'):3,
                        ('u','z'):0, ('v','z'):0}.  This sets the maximum order for cross terms
                        between these pairs.  Furthermore, any pairs for which you want to skip
                        cross terms (max=0) may be omitted from the dict.
    :param solver:      Which solver to use.  Solvers available are "scipy", "qr", "jax",
                        "cpp", "pcg". See above for details. [default: 'scipy']
    :param pcg_tol:     Relative residual at which the "pcg" solver stops. [default: 1.e-12]
    :param pcg_max_iter: Maximum number of conjugate gradient iterations for the "pcg" solver
                        before falling back to the direct solver. [default: 500]
    :param pcg_precond_nstars: For stars fit with ``PixelGrid(cache_design='separable')``,
                        the number of stars (evenly spaced in the list) whose A_i^T A_i are
                        formed to build the "pcg" preconditioner.  None means all of them.
                        [default: 50]
    :param logger:      A logger object for logging debug info. [default: None]
    """
    _type_name = 'BasisPolynomial'

    @classmethod
    def parseKwargs(cls, config, base=None, logger=None):
        req = {'order': None}
        opt = {
            'keys': list,
            'max_order': (dict, int),
            'solver': str,
            'use_qr': bool,
            'pcg_tol': float,
            'pcg_max_iter': int,
            'pcg_precond_nstars': int,
        }
        kwargs = galsim.config.GetAllParams(config, base, req=req, opt=opt)[0]
        kwargs['logger'] = logger
        return kwargs

    def __init__(
            self,
            order,
            keys=('u','v'),
            max_order=None,
            solver="scipy",
            use_qr=False,
            pcg_tol=1.e-12,
            pcg_max_iter=500,
            pcg_precond_nstars=50,
            logger=None
        ):
        super(BasisPolynomial, self).__init__()

        logger = LoggerWrapper(logger)

        self._keys = keys
        self.pcg_tol = pcg_tol
        self.pcg_max_iter = pcg_max_iter
        self.pcg_precond_nstars = pcg_precond_nstars
        if hasattr(order,'__len__'):
            if not len(order)==len(keys):
                raise ValueError('Number of provided orders does not match number of keys')
            self._orders = order
        else:
            self._orders = (order,) * len(keys)

        if max_order is None:
            self._max_order = np.max(self._orders)
        else:
            self._max_order = max_order

        self.solver = solver

        valid_solver = ["scipy", "qr", "jax", "cpp", "pcg"]

        if solver not in valid_solver:
            raise ValueError(f"{solver} is not a valid solver. Valid solver are {valid_solver}")

        # To match old API when jax and cpp were not part of solving
        # basis interp.
        if use_qr and solver not in ["scipy", "qr"]:
            raise NotImplementedError(f"use_qr and {solver} are not compatible")
        if use_qr:
            logger.error("WARNING: use_qr=True is deprecated. "
                         "Use solver='qr' instead.")
            self.solver = "qr"

        if not CAN_USE_JAX and self.solver == "jax":
            logger.info("JAX not installed. Reverting to numpy/scipy.")
            self.solver = "scipy"

        if np.any(np.array(self._orders) < 0):
            # Exception if we have any requests for negative orders
            raise ValueError('Negative polynomial order specified')

        self.kwargs = {
            'order' : order,
            'max_order' : max_order,
            'keys' : keys,
            'solver': solver,
        }
        if solver == "pcg":
            # Only write these when relevant, so files made with other solvers are unchanged.
            self.kwargs['pcg_tol'] = pcg_tol
            self.kwargs['pcg_max_iter'] = pcg_max_iter
            if pcg_precond_nstars != 50:
                # Only write a non-default value, so existing files are unchanged.
                self.kwargs['pcg_precond_nstars'] = pcg_precond_nstars

        # Now build a mask that picks the desired polynomial products
        # Start with 1d arrays giving orders in all dimensions
        ord_ranges = [np.arange(order+1,dtype=int) for order in self._orders]
        # Nifty trick to produce n-dim array holding total order
        sumorder = np.sum(np.meshgrid(*ord_ranges, indexing='ij'), axis=0)

        if isinstance(self._max_order, dict):
            # This code is not particularly efficient.  Hopefully it doesn't matter.
            # Basically set a maxorder for each element in sumorder based on whether it is
            # a) a power of a single key.  Use the order for that key.
            # b) a cross-product of multiple keys.  Use it only if it is in the max_order dict.
            max_orders = np.zeros_like(sumorder)

            def get_indices(arr, pre=()):
                # Get the index tuples of the given multi-dimensional array.
                if not isinstance(arr, np.ndarray):
                    yield pre
                else:
                    for i in range(len(arr)):
                        yield from get_indices(arr[i], pre + (i,))
            for index in get_indices(sumorder):
                for k, order in enumerate(self._orders):
                    if index[k] > 0 and all(index[j] == 0 for j in range(len(index)) if j != k):
                        max_orders[index] = order
                for keys, order in self._max_order.items():
                    kk = [keys.index(key) for key in keys]
                    ok = True
                    for k in range(len(self._orders)):
                        if index[k] > 0 and k not in kk: ok = False
                        if index[k] == 0 and k in kk: ok = False
                    if ok:
                        max_orders[index] = order
        else:
            max_orders = self._max_order

        self._mask = sumorder <= max_orders

    def getProperties(self, star):
        return np.array([star.data[k] for k in self._keys], dtype=float)

    @property
    def property_names(self):
        """List of properties used by this interpolant.
        """
        return self._keys

    def basis(self, star):
        """Return 1d array of polynomial basis values for this star

        :param star:   A Star instance

        :returns:      1d numpy array with values of u^i v^j for 0<i+j<=order
        """
        # Get the interpolation key values
        vals = self.getProperties(star)

        # Make 1d arrays of all needed powers of keys
        pows1d = []
        for i,o in enumerate(self._orders):
            p = np.ones(o+1,dtype=float)
            p[1:] = vals[i]
            pows1d.append(np.cumprod(p))

        # Make outer product of all these powers
        if len(pows1d) == 2:
            # This is faster than the line below.
            pows2d = np.outer(*pows1d)
        else:
            pows2d = np.prod(np.meshgrid(*pows1d, indexing='ij'), axis=0)

        # Return linear array of terms making total power constraint
        return pows2d[self._mask]

    def constant(self, value=1.):
        """Return 1d array of coefficients that represent a polynomial with constant value.

        :param value:  The value to use as the constant term.  [default: 1.]

        :returns:      1d numpy array with values of u^i v^j for 0<i+j<=order
        """
        out = np.zeros( np.count_nonzero(self._mask), dtype=float)
        out[0] = value  # The constant term is always first.
        return out

    def _finish_write(self, writer):
        """Write the solution.

        :param writer:      A writer object that encapsulates the serialization format.
        """
        if self.q is None:
            raise RuntimeError("Solution not set yet.  Cannot write this BasisPolynomial.")

        dtypes = [ ('q', float, self.q.shape) ]
        data = np.zeros(1, dtype=dtypes)
        data['q'] = self.q
        writer.write_table('solution', data)

    def _finish_read(self, reader):
        """Read the solution.

        :param reader:      A reader object that encapsulates the serialization format.
        """
        data = reader.read_table('solution')
        assert data is not None
        self.q = data['q'][0]
