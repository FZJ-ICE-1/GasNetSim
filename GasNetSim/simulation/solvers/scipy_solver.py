import numpy as np
from scipy import optimize

from .base_solver import Solver, SolveResult


class ScipySolver(Solver):
    """
    Thin wrapper around scipy.optimize.root.

    Useful for benchmarking against the hand-rolled Newton-Raphson or for
    accessing scipy's globalization strategies (Krylov-Newton, Levenberg-
    Marquardt, etc.) without changing the formulation.

    Parameters
    ----------
    method : str
        One of scipy's root-finding methods: 'hybr' (default), 'lm',
        'broyden1', 'broyden2', 'anderson', 'linearmixing',
        'diagbroyden', 'excitingmixing', 'krylov', 'df-sane'.
        Methods 'hybr' and 'lm' use the Jacobian; others do not.
    options : dict, optional
        Passed directly to scipy.optimize.root as the `options` argument.
    **root_kwargs
        Any additional keyword arguments forwarded to scipy.optimize.root.

    scipy_tol : float
        Passed to scipy.optimize.root as ``tol``. Its meaning depends on the
        method (for "hybr" and "lm" a relative change of x), so it is not the
        residual tolerance and is set tight by default.

    Notes
    -----
    As for every Solver, the solve counts as converged when max|F(x)| <= tol
    at the returned x; scipy's own success flag is reported in the message
    only. The Jacobian passed to scipy is Problem.jacobian, i.e. dF/dx.
    """

    def __init__(self, method: str = "hybr", options: dict = None,
                 scipy_tol: float = 1e-12, **root_kwargs):
        self.method = method
        self.options = options or {}
        self.scipy_tol = scipy_tol
        self.root_kwargs = root_kwargs

    def solve(self, residual_fn, jacobian_fn, x0, tol, max_iter):
        # Methods that use the Jacobian
        uses_jacobian = self.method in ("hybr", "lm")
        # MINPACK hybr and df-sane count function evaluations; the other
        # methods use maxiter. Keep caller-supplied options authoritative.
        limit_option = "maxfev" if self.method in ("hybr", "df-sane") else "maxiter"

        result = optimize.root(
            residual_fn,
            x0,
            jac=jacobian_fn if uses_jacobian else None,
            method=self.method,
            tol=self.scipy_tol,
            options={limit_option: max_iter, **self.options},
            **self.root_kwargs,
        )

        residual = np.asarray(residual_fn(result.x), dtype=float)
        error = float(np.max(np.abs(residual))) if residual.size else 0.0
        converged = bool(np.isfinite(error) and error <= tol)
        return SolveResult(
            x=result.x,
            converged=converged,
            n_iter=result.nfev,
            message=f"max|F| = {error:.3e} (tolerance {tol:.1e}); scipy: {result.message}",
        )
