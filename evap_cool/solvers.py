import mpmath as mp

# ---------------------------------------------------------------------------
# Newton-Raphson solvers
# ---------------------------------------------------------------------------
def newton_raphson_1var(func, dfunc, x_lo, x_hi, dx, tol=1e-7,
                        max_iter=10000, precision=20):
    """
    Find a root of *func* in [x_lo, x_hi] using bracketing + Newton-Raphson.

    The interval is scanned in steps of *dx*; the first sign change triggers
    Newton-Raphson refinement from that point.

    Parameters
    ----------
    func : callable
        Scalar function whose root is sought.
    dfunc : callable
        Derivative of *func*.
    x_lo, x_hi : float
        Bracketing window.
    dx : float
        Scanning step size.
    tol : float
        Convergence tolerance on successive iterates.
    max_iter : int
        Maximum Newton-Raphson iterations.
    precision : int
        Number of significant digits kept via mpmath.

    Returns
    -------
    float
        Approximate root, or None if no sign change is found.
    """
    x = x_lo
    while x < x_hi:
        if func(x) * func(x + dx) < 0:
            x_n = x
            for _ in range(max_iter):
                x_prev = x_n
                x_n = x_n - func(x_n) / dfunc(x_n)
                if abs(x_n - x_prev) < tol:
                    break
            nstr_result = mp.nstr(x_n, precision)
            if nstr_result is None:
                raise ValueError("mpmath.nstr returned None unexpectedly")
            return float(nstr_result)
        x += dx
    return None


def newton_raphson_2var_fused(jacobian_func, T_init, mu_init, dT, dmu):
    """
    One step of the 2-variable Newton-Raphson method using a fused Jacobian.

    Unlike the non-fused variant, *jacobian_func* computes all needed polylogs
    **once** per (T, μ) evaluation and returns all six quantities together.
    This eliminates redundant polylog calls across f, g, and their partials.

    Parameters
    ----------
    jacobian_func : callable(T, mu) -> tuple of 6 mpf
        Must return (f_val, g_val, f_x_val, f_y_val, g_x_val, g_y_val)
        where f and g are the two equations, and the rest are their partial
        derivatives with respect to T (x) and μ (y).
    T_init, mu_init : float
        Current guess for temperature and chemical potential.
    dT, dmu : float
        Initial perturbation offsets applied before the NR step.

    Returns
    -------
    list of float
        [T_new, mu_new] after one NR correction.
    """
    T_n = T_init + dT
    mu_n = mu_init - dmu

    f_val, g_val, f_x_val, f_y_val, g_x_val, g_y_val = jacobian_func(T_n, mu_n)

    det = f_x_val * g_y_val - f_y_val * g_x_val

    T_new = T_n + (f_y_val * g_val - f_val * g_y_val) / det
    mu_new = mu_n + (f_val * g_x_val - f_x_val * g_val) / det

    return [T_new, mu_new]


def newton_raphson_2var_fused_real(jacobian_func, T_init, mu_init,
                                   dT, dmu, precision=50):
    """
    Same as newton_raphson_2var_fused but returns real parts with specified
    precision.  Useful when mpmath polylog evaluations introduce negligible
    imaginary parts (e.g. quadrupole trap).
    """
    result = newton_raphson_2var_fused(jacobian_func, T_init, mu_init, dT, dmu)
    nstr_T = mp.nstr(mp.re(result[0]), precision)
    nstr_mu = mp.nstr(mp.re(result[1]), precision)
    if nstr_T is None or nstr_mu is None:
        raise ValueError("mpmath.nstr returned None unexpectedly")
    return [float(nstr_T), float(nstr_mu)]

def newton_raphson_2var_solve(jacobian_func, T_init, mu_init, *,
                              N_scale, E_scale, rtol=1e-12, max_iter=60,
                              keep_mu_negative=False, real_part=True,
                              stats=None):
    """Iterate Newton on (T, mu) until |f|/N_scale < rtol and |g|/E_scale < rtol.

    Converged counterpart of `newton_raphson_2var_fused`: the iteration
    starts exactly at (T_init, mu_init) -- no offsets are applied -- and
    is repeated until both residuals are below `rtol` relative to their
    scales.  The arithmetic runs at the current mpmath precision; only the
    returned values are cast to float.

    Parameters
    ----------
    jacobian_func : callable(T, mu) -> tuple of 6
        Same contract as for `newton_raphson_2var_fused`:
        (f, g, df/dT, df/dmu, dg/dT, dg/dmu), with f = N(T, mu) - N_target
        and g = E(T, mu) - E_target.
    T_init, mu_init : float
        Starting point (normally the previous equilibrium state).
    N_scale, E_scale : float
        Scales of the two residuals (normally N_target and E_target).
    rtol : float
        Relative residual tolerance.
    max_iter : int
        Maximum number of Newton updates.
    keep_mu_negative : bool
        Reject steps that give mu >= 0 (bosons below T_c).
    real_part : bool
        Take mp.re of every Jacobian entry (strips the tiny imaginary
        residues mpmath polylogs can return).
    stats : dict or None
        If a dict is given it is filled with diagnostics:
        ``n_iter`` (Newton updates), ``n_halvings`` (total step halvings)
        and ``max_halvings`` (largest number of halvings in one update).

    Backtracking
    ------------
    If a full Newton step gives T <= 0, a non-finite T, mu or Jacobian
    entry, an arithmetic error in `jacobian_func`, or (when
    `keep_mu_negative`) mu >= 0, the step is halved, up to 40 times.

    Returns
    -------
    (T, mu, n_iter) : (float, float, int)

    Raises
    ------
    ArithmeticError
        No convergence within `max_iter` updates, failed backtracking, a
        singular Jacobian, or a non-finite value at the starting point.
    """
    max_halvings = 40
    N_scale = abs(mp.mpf(N_scale))
    E_scale = abs(mp.mpf(E_scale))
    rtol = mp.mpf(rtol)

    def _evaluate(T, mu):
        vals = jacobian_func(T, mu)
        if real_part:
            vals = tuple(mp.re(v) for v in vals)
        if not all(mp.isfinite(v) for v in vals):
            raise ArithmeticError("non-finite Jacobian entry")
        return vals

    def _residuals(vals):
        return abs(vals[0]) / N_scale, abs(vals[1]) / E_scale

    T = mp.mpf(T_init)
    mu = mp.mpf(mu_init)
    try:
        vals = _evaluate(T, mu)
    except (ArithmeticError, ValueError) as exc:
        raise ArithmeticError(
            f"newton_raphson_2var_solve: cannot evaluate the Jacobian at the "
            f"starting point T={float(T):.6e}, mu={float(mu):.6e} ({exc})"
        ) from exc

    n_halvings_total = 0
    max_halvings_seen = 0
    n_iter = 0

    def _fill_stats():
        if stats is not None:
            stats["n_iter"] = n_iter
            stats["n_halvings"] = n_halvings_total
            stats["max_halvings"] = max_halvings_seen

    while True:
        rf, rg = _residuals(vals)
        if rf < rtol and rg < rtol:
            _fill_stats()
            return float(T), float(mu), n_iter
        if n_iter >= max_iter:
            _fill_stats()
            raise ArithmeticError(
                f"newton_raphson_2var_solve: no convergence after {max_iter} "
                f"iterations (|f|/N = {float(rf):.3e}, |g|/E = {float(rg):.3e}, "
                f"rtol = {float(rtol):.1e}) at T={float(T):.6e}, mu={float(mu):.6e}"
            )

        f_val, g_val, f_x, f_y, g_x, g_y = vals
        det = f_x * g_y - f_y * g_x
        if det == 0 or not mp.isfinite(det):
            _fill_stats()
            raise ArithmeticError(
                f"newton_raphson_2var_solve: singular Jacobian at "
                f"T={float(T):.6e}, mu={float(mu):.6e}"
            )
        dT_step = (f_y * g_val - f_val * g_y) / det
        dmu_step = (f_val * g_x - f_x * g_val) / det

        lam = mp.mpf(1)
        accepted = False
        for n_half in range(max_halvings + 1):
            T_c = T + lam * dT_step
            mu_c = mu + lam * dmu_step
            ok = (mp.isfinite(T_c) and mp.isfinite(mu_c) and T_c > 0
                  and not (keep_mu_negative and mu_c >= 0))
            if ok:
                try:
                    vals_c = _evaluate(T_c, mu_c)
                except (ArithmeticError, ValueError):
                    ok = False
            if ok:
                accepted = True
                break
            lam /= 2

        if not accepted:
            _fill_stats()
            raise ArithmeticError(
                f"newton_raphson_2var_solve: backtracking failed after "
                f"{max_halvings} halvings at iteration {n_iter + 1} "
                f"(T={float(T):.6e}, mu={float(mu):.6e}, full step "
                f"dT={float(dT_step):.3e}, dmu={float(dmu_step):.3e}"
                f"{', keep_mu_negative' if keep_mu_negative else ''})"
            )

        n_halvings_total += n_half
        max_halvings_seen = max(max_halvings_seen, n_half)
        T, mu, vals = T_c, mu_c, vals_c
        n_iter += 1
