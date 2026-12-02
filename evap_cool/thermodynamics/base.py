"""
Trap base class for semiclassical evaporative cooling.

A Trap encodes everything physically distinctive about a trapping
geometry: its density-of-states exponent (via the recurrence specs),
its dimensional parameters (volume, frequencies, gradients), and the
trap-specific portions of the Jacobian and equation-of-state.

Subclasses are expected to:
  - set `recurrences` (typically via `pure_geometry_recurrences(s)`),
  - set `s`  (the density-of-states exponent),
  - set `name` (human-readable identifier, used by storage and plots),
  - implement `equilibrium_N(T, mu, sign)` and `equilibrium_E(T, mu, sign)`,
  - implement `fused_jacobian(T, mu, N_target, E_target, sign)`,
  - implement `mb_temperature(Q, T)`,
  - accept a `cut_model` keyword (default "energy") and forward it to
    `Trap.__init__`,
  - override `condensation_mu(T)` if BE condensation does not happen at
    mu = 0 (energies not measured from the trap minimum).

The truncated-step recurrence machinery (truncated_NEO) lives on the
base class; it is generic across all pure geometries.  `cut_model`
selects the truncation:

  * "energy" (default since v0.2.0, the model of the book): every atom with
    H = p^2/2m + U(r) > eps_c is removed (`energy_cut_recurrences(s)`,
    built lazily on first use);
  * "momentum" (v0.1.0 legacy, see evap_cool.legacy): |p| <= q_c at every
    r, the subclass's `recurrences` (`pure_geometry_recurrences(s)`).

The two coincide only in the box (s = 3/2).

The base class also decides whether a Bose gas condenses after a cut
(`condensation_mu`, `condenses_after_cut`), which the evaporation loop
uses to stop BE runs at T_c (book subsec:BE-cond).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import mpmath as mp

from evap_cool.polylog import g_full
from evap_cool.recurrences import Recurrence, evaluate_fused, energy_cut_recurrences
from evap_cool.solvers import newton_raphson_1var
from .maxwell_boltzmann import (
    mb_particle_number as _mb_particle_number_kernel,
    mb_particle_number_energy_cut as _mb_particle_number_energy_cut_kernel,
    mb_temperature as _mb_temperature_kernel,
    mb_temperature_energy_cut as _mb_temperature_energy_cut_kernel,
    mb_state_functions_pure_geometry,
    mb_thermal_coefficients_pure_geometry,
)
from .equilibrium import (
    equilibrium_state_functions_pure_geometry,
    equilibrium_thermal_coefficients_pure_geometry,
)

# Truncation models accepted by Trap.cut_model.
_CUT_MODELS = ("momentum", "energy")

@dataclass
class Trap(ABC):
    """Abstract base class for trapping potentials.

    Attributes
    ----------
    name : str
        Human-readable trap name (e.g. "box", "quadrupole", "oscillator").
    s : float
        Density-of-states exponent. g(eps) ~ eps^(s-1).
    recurrences : dict[str, Recurrence]
        Mapping {"N": ..., "E": ..., "Omega": ...} of the momentum-cut
        (v0.1.0) recurrence specs.  The energy-cut specs are built from `s`.
    kB : float
        Boltzmann constant in the unit system used by this Trap instance.
        Bound at construction so the same Trap class can be used in SI
        or eV unit systems without global state.
    cut_model : str
        Truncation model, "energy" (default: `energy_cut_recurrences(s)`)
        or "momentum" (v0.1.0 legacy: `recurrences`).  Used by
        `truncated_NEO`, `mb_particle_number` and `mb_temperature` unless
        overridden per call.
    """
    name: str
    s: float
    recurrences: dict[str, Recurrence]
    kB: float
    cut_model: str = "energy"

    def __post_init__(self):
        self._resolve_cut_model(None)

    # ------------------------------------------------------------------
    # Cut-model selection
    # ------------------------------------------------------------------
    def _resolve_cut_model(self, cut_model: str | None) -> str:
        """Return the effective cut model: `cut_model`, or self.cut_model if None."""
        effective = self.cut_model if cut_model is None else cut_model
        if effective not in _CUT_MODELS:
            raise ValueError(
                f"cut_model must be 'momentum' or 'energy', got {effective!r}."
            )
        return effective

    def _recurrences_for(self, cut_model: str) -> dict[str, Recurrence]:
        """Recurrence specs for a resolved cut model.

        The energy-cut specs are built on first use and cached on the
        instance, so nothing changes for momentum-cut runs.
        """
        if cut_model == "momentum":
            return self.recurrences
        if self.__dict__.get("_energy_cut_recurrences") is None:
            self._energy_cut_recurrences = energy_cut_recurrences(self.s)
        return self._energy_cut_recurrences

    # ------------------------------------------------------------------
    # Truncation step (generic across all pure geometries)
    # ------------------------------------------------------------------
    def truncated_NEO(
        self,
        N: float,
        T: float,
        mu: float,
        E: float,
        Omega: float,
        Q: float,
        sign: int,
        cut_model: str | None = None,
    ) -> tuple[Any, Any, Any]:
        """Apply one evaporation cut: return new (N, E, Omega) before rethermalization.

        Computes the three ratios (N1/N0, E1/E0, Omega1/Omega0) via the
        fused recurrence evaluator (sharing polylog calls across the three
        observables), then multiplies by the current dimensional values.

        Parameters
        ----------
        N, T, mu, E, Omega : float
            Current thermodynamic state (dimensional).
        Q : float
            Cut-off temperature for this step (same units as T).
        sign : int
            +1 for bosons, -1 for fermions.
        cut_model : {"momentum", "energy"} or None
            Truncation model for this call.  None (default) uses
            `self.cut_model`.

        Returns
        -------
        (N1, E1, Omega1) : tuple of mpf
            Post-cut, pre-rethermalization values.
        """
        alpha = mp.mpf(mu) / (self.kB * mp.mpf(T))
        eta_c = mp.mpf(Q) / mp.mpf(T)

        recurrences = self._recurrences_for(self._resolve_cut_model(cut_model))
        ratios = evaluate_fused(recurrences, alpha, eta_c, sign)
        return (ratios["N"] * N, ratios["E"] * E, ratios["Omega"] * Omega)

    # ------------------------------------------------------------------
    # Equilibrium equations of state — trap-specific
    # ------------------------------------------------------------------
    @abstractmethod
    def equilibrium_N(self, T: float, mu: float, sign: int) -> Any:
        """Equilibrium particle number  N(T, mu)  for this trap."""

    @abstractmethod
    def equilibrium_E(self, T: float, mu: float, sign: int) -> Any:
        """Equilibrium internal energy  E(T, mu)  for this trap."""

    def equilibrium_Omega(self, T: float, mu: float, sign: int) -> Any:
        """Equilibrium grand potential. Default uses Omega = -E/s.

        This identity holds only at thermodynamic equilibrium for pure-
        geometry traps. Override in subclasses if the relation differs
        (e.g. for mixed geometries).
        """
        return -self.equilibrium_E(T, mu, sign) / self.s

    def peak_phase_space_density(self, T: float, mu: float, sign: int) -> Any:
        """Peak phase-space density D = n(r_min) lambda^3 at (T, mu).

        Book sec:compare, Eq. (eff-all): for a trap whose minimum is at
        U = 0, D = k_{3/2}(alpha) with alpha = mu / (kB T):
        g_{3/2}(alpha) for bosons (sign +1), f_{3/2}(alpha) for fermions
        (sign -1), e^alpha for Maxwell-Boltzmann (sign 0).  A trap whose
        energy zero is not at its minimum overrides this.

        Returns the value as computed (mpf, or mpc with a spurious
        imaginary residue for fermions with alpha > 0, like the other
        equilibrium functions).
        """
        alpha = mp.mpf(mu) / (self.kB * mp.mpf(T))
        if sign == 0:
            return mp.exp(alpha)
        return g_full(mp.mpf(3) / 2, alpha, sign)

    # ------------------------------------------------------------------
    # Bose-Einstein condensation after a cut (book subsec:BE-cond)
    # ------------------------------------------------------------------
    def condensation_mu(self, T: float) -> float:
        """Chemical potential at which the Bose gas condenses at temperature T.

        Default 0: energies are measured from the trap minimum U = 0
        (book sec:step), so the ground state has zero energy and mu is
        pinned at 0 below T_c.  A trap whose energy zero is elsewhere
        overrides this.
        """
        return 0.0

    def condenses_after_cut(self, N1, E1, T_hint, *, rtol: float = 1e-14,
                            max_iter: int = 400) -> bool:
        """True if a Bose gas with post-cut (N1, E1) rethermalizes below T_c.

        Book subsec:BE-cond, Eq. (BE-twophase).  If the rethermalized gas is
        condensed, mu = mu_c (= `condensation_mu`, 0 by default) and the
        energy, carried by the thermal cloud alone, fixes the temperature
        T*:
            E(T*, mu_c(T*)) = E1 ;
        the number then fixes the condensate, N_c1 = N1 - N(T*, mu_c(T*)).
        That branch is consistent iff N_c1 >= 0, so the gas ends condensed
        iff
            N1 >= N(T*, mu_c(T*)),
        and otherwise rethermalizes with mu < mu_c (the step is ordinary).
        For a power-law trap (index delta = s, N_T ~ T^delta) this is the
        threshold of the book,
            N1 / N_T0 >= zeta(delta) [K_{delta+1} / zeta(delta+1)]^(delta/(delta+1)),
        i.e., for a gas with no condensate before the cut,
            K_delta^(delta+1) / K_{delta+1}^delta
                >= zeta(delta)^(delta+1) / zeta(delta+1)^delta,
        with K_x = G_x(alpha0, eta) the truncated Bose functions.  The
        generic implementation below uses only `equilibrium_E`,
        `equilibrium_N` and `condensation_mu`, so it holds for any trap.

        Method: T* is bracketed starting from `T_hint` (normally the pre-cut
        temperature) by doubling / halving T, then bisected in ln T.  Both
        E(T, mu_c(T)) and N(T, mu_c(T)) are assumed to increase with T
        (true whenever mu_c is constant: the thermal cloud at the
        condensation point grows with T).  The bisection stops as soon as
        the comparison is decided: N1 >= N(T_hi) => condensed,
        N1 < N(T_lo) => not condensed, since T_lo <= T* <= T_hi.  Close to
        the threshold it continues until the ln T bracket is narrower than
        `rtol` (or `max_iter` halvings) and compares at its midpoint.

        Parameters
        ----------
        N1, E1 : float
            Post-cut particle number and energy (conserved by the
            rethermalization).
        T_hint : float
            Starting temperature for the bracket search.
        rtol : float
            Width in ln T at which an undecided bisection stops.
        max_iter : int
            Maximum number of bracket expansions, and of bisections.

        Returns
        -------
        bool
            True if the post-cut gas ends condensed (below T_c).

        Raises
        ------
        ArithmeticError
            No bracket for T* within `max_iter` doublings / halvings
            (non-positive or non-finite E1, or a non-monotone E).
        """
        N1 = mp.mpf(N1)
        E1 = mp.mpf(E1)
        if not (mp.isfinite(E1) and E1 > 0 and mp.isfinite(N1)):
            raise ArithmeticError(
                f"condenses_after_cut: invalid post-cut state N1={N1}, E1={E1}"
            )

        def at_condensation(lnT):
            T = mp.exp(lnT)
            mu_c = self.condensation_mu(T)
            return (mp.re(self.equilibrium_E(T, mu_c, +1)),
                    mp.re(self.equilibrium_N(T, mu_c, +1)))

        ln2 = mp.log(2)
        lo = hi = mp.log(mp.mpf(T_hint))
        E_lo, N_lo = E_hi, N_hi = at_condensation(lo)

        # Bracket T*:  E(lo) <= E1 <= E(hi).
        n = 0
        while E_lo > E1:
            hi, E_hi, N_hi = lo, E_lo, N_lo
            lo -= ln2
            E_lo, N_lo = at_condensation(lo)
            n += 1
            if n > max_iter:
                raise ArithmeticError("condenses_after_cut: no lower bracket for T*")
        while E_hi < E1:
            lo, E_lo, N_lo = hi, E_hi, N_hi
            hi += ln2
            E_hi, N_hi = at_condensation(hi)
            n += 1
            if n > max_iter:
                raise ArithmeticError("condenses_after_cut: no upper bracket for T*")

        # Bisect in ln T until the comparison with N(T*) is decided.
        for _ in range(max_iter):
            if N1 >= N_hi:
                return True
            if N1 < N_lo:
                return False
            if hi - lo < rtol:
                break
            mid = (lo + hi) / 2
            E_mid, N_mid = at_condensation(mid)
            if E_mid > E1:
                hi, E_hi, N_hi = mid, E_mid, N_mid
            else:
                lo, E_lo, N_lo = mid, E_mid, N_mid
        return bool(N1 >= at_condensation((lo + hi) / 2)[1])

    @property
    def volume_global(self) -> float:
        """Generalized volume V_g of the trap (book V, Table 2.1).

        Constant through evaporation; N_T(T) is proportional to it.  Book
        conventions (defaults):
            BoxTrap         V_g = V                    (volume in m³)
            BoxOscTrap      V_g = Sigma / omega_z
            OscBoxTrap      V_g = L / omega_perp²,     omega_perp² = omega_x omega_y
            OscillatorTrap  V_g = omega_bar⁻³,         omega_bar³ = omega_x omega_y omega_z
            QuadrupoleTrap  V_g = 4 / A_bar³           (geometry="anisotropic")
        v0.1.0 conventions (see evap_cool.legacy): QuadrupoleTrap
        geometry="spherical" gives 1 / A_bar³; the mixed traps used a literal
        V_g = (100 um)³.  Subclasses must override.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must define `volume_global`."
        )


    def equilibrium_state_functions(self, N, T, mu, E, sign):
        """Equilibrium Ω, S, P, H, F, G at the rethermalized point.

        Ω, S, P are computed from polylog formulas; H, F, G are derived
        algebraically. Pure-geometry generic — mixed traps may override
        if their identities differ.

        Parameters
        ----------
        N, T, mu, E : float
            Equilibrium state at this step.
        sign : int
            +1 bosons, -1 fermions.

        Returns
        -------
        dict
            Keys: Omega, S, P, H, F, G, alpha.
        """
        return equilibrium_state_functions_pure_geometry(
            self.s, N, T, mu, E, self.volume_global, self.kB, sign,
        )


    def equilibrium_thermal_coefficients(self, N, T, mu, sign):
        """Equilibrium C_V, C_P, κ_T, B_P at (T, μ).

        Pure-geometry generic. Three polylog evaluations.

        Parameters
        ----------
        N, T, mu : float
            Equilibrium state at this step. (E not needed.)
        sign : int
            +1 bosons, -1 fermions.

        Returns
        -------
        dict
            Keys: CV, CP, kappa_T, B_P.
        """
        return equilibrium_thermal_coefficients_pure_geometry(
            self.s, N, T, mu, self.volume_global, self.kB, sign,
        )

    # ------------------------------------------------------------------
    # Fused Jacobian for the (T, mu) Newton-Raphson rethermalization
    # ------------------------------------------------------------------
    @abstractmethod
    def fused_jacobian(
        self,
        T: float,
        mu: float,
        N_target: float,
        E_target: float,
        sign: int,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        """Return (f, g, df/dT, df/dmu, dg/dT, dg/dmu) for the NR solver.

        f := equilibrium_N(T, mu) - N_target
        g := equilibrium_E(T, mu) - E_target

        Implementations should share polylog evaluations across f, g and
        their partials — a single (T, mu) point should require at most
        one evaluation of g_{s-1}, g_s, and g_{s+1}.

        See `evap_cool.solvers.newton_raphson_2var_fused` for the
        consuming side of this contract.
        """

    def _power_law_fused_jacobian(self, T, mu, N_target, E_target, sign):
        """Generic `fused_jacobian` for a power-law trap of index s = self.s.

        Same contract and formulas as the per-trap versions (box.py,
        oscillator.py, quadrupole.py, mixed.py), written once for any s.
        Used ONLY by traps added in v0.2.0 (QuarticTrap; HarmonicForceTrap
        does not use it); the v0.1.0 traps keep their own code so that
        legacy runs stay bit-identical.

        With alpha = mu / (kB T), A(T) = self._prefactor_N(T) ~ T^s,
        u = k_{s+1}/k_s and u' = du/dalpha = 1 - k_{s-1} k_{s+1} / k_s^2:

            f       = A k_s - N_target
            g       = s N_target kB T u - E_target
            df/dT   = A [ (s/T) k_s - (alpha/T) k_{s-1} ]
            df/dmu  = A k_{s-1} / (kB T)
            dg/dT   = s N_target kB (u - alpha u')
            dg/dmu  = s N_target u'

        As in the per-trap versions, g uses N_target in place of
        N_eq(T, mu); it equals E_eq - E_target wherever f = 0, so the root
        is the same.  Three polylog evaluations: k_{s-1}, k_s, k_{s+1}.

        Returns
        -------
        (f, g, df/dT, df/dmu, dg/dT, dg/dmu)
        """
        s = self.s
        T = mp.mpf(T)
        mu = mp.mpf(mu)
        alpha = mu / (self.kB * T)

        k_lo = g_full(s - 1, alpha, sign)
        k_0 = g_full(s, alpha, sign)
        k_hi = g_full(s + 1, alpha, sign)

        A = self._prefactor_N(T)

        u = k_hi / k_0
        up = 1 - k_lo * k_hi / k_0**2

        f_val = A * k_0 - N_target
        g_val = s * N_target * self.kB * T * u - E_target

        f_y_val = (A / (self.kB * T)) * k_lo
        f_x_val = A * ((s / T) * k_0 - (alpha / T) * k_lo)

        g_y_val = s * N_target * up
        g_x_val = s * N_target * self.kB * (u - alpha * up)

        return (f_val, g_val, f_x_val, f_y_val, g_x_val, g_y_val)

    # ------------------------------------------------------------------
    # Maxwell-Boltzmann (classical) limit — trap-specific via d/2 factor
    # ------------------------------------------------------------------
    def mb_particle_number(self, N, Q, T, cut_model=None):
        """MB-limit post-cut particle number.

        Momentum cut: the trap-independent kernel, N1/N0 = P(3/2, Q/T).
        Energy cut: N1/N0 = P(s, Q/T).  `cut_model` None uses self.cut_model.
        """
        if self._resolve_cut_model(cut_model) == "energy":
            return _mb_particle_number_energy_cut_kernel(N, Q, T, s=self.s)
        return _mb_particle_number_kernel(N, Q, T)

    def mb_temperature(self, Q, T, cut_model=None):
        """MB-limit post-cut temperature. Default implementation handles all
        pure-geometry traps; mixed traps may override.

        Dispatches on the cut model like `mb_particle_number`.
        """
        if self._resolve_cut_model(cut_model) == "energy":
            return _mb_temperature_energy_cut_kernel(self.s, Q, T)
        return _mb_temperature_kernel(self.s, Q, T)

    # ------------------------------------------------------------------
    # Maxwell-Boltzmann equilibrium thermodynamics
    #
    # In the MB limit µ and E are slaved to (N, T) via the trap's A(T)
    # prefactor:  N = A(T) e^α  ⇒  α = ln(N / A(T)).  Every subclass
    # already implements A(T) as `_prefactor_N(T)` (the coefficient of
    # g_s(α) in equilibrium_N), so `mb_alpha` is generic; the two
    # wrappers below thread the result through the maxwell_boltzmann
    # kernels. No per-trap MB code is needed.
    # ------------------------------------------------------------------
    def mb_alpha(self, N, T):
        """MB reduced chemical potential α = µ/(kB T) = ln(N / A(T)).

        A(T) is the trap-specific prefactor of e^α in N (see Sec. 5 of
        the MB limit notes). It is exposed by every subclass as
        `_prefactor_N(T)`.
        """
        return mp.log(mp.mpf(N) / self._prefactor_N(T))

    def mb_peak_phase_space_density(self, N, T):
        """MB peak phase-space density D = e^alpha at (N, T).

        Used by `compute_mb_run_thermodynamics`.  The value is
        exp(`mb_alpha`(N, T)), identical to the e^alpha that the MB
        post-processing formed before v0.2.0.  A trap whose energy zero
        is not at its minimum overrides this (HarmonicForceTrap: e^alpha').
        """
        return mp.exp(self.mb_alpha(N, T))

    def mb_state_functions(self, N, T, f_convention="book"):
        """MB equilibrium Ω, S, P, H, F, G (+ derived µ, E) at (N, T).

        Statistics-independent (no `sign` argument). µ and E are
        returned because they are determined by (N, T) in the MB limit,
        unlike the quantum case where they are stored inputs.

        Parameters
        ----------
        N, T : float
            Particle number and temperature.
        f_convention : {"book", "v0.1.0"}
            Free-energy convention, passed to
            `mb_state_functions_pure_geometry`: "book" (default)
            F = NkT(α - 1); "v0.1.0" F = NkT(α + 1) (legacy).

        Returns
        -------
        dict
            Keys: Omega, S, P, H, F, G, alpha, Mu, E.
        """
        alpha = self.mb_alpha(N, T)
        return mb_state_functions_pure_geometry(
            self.s, N, T, alpha, self.volume_global, self.kB,
            f_convention=f_convention,
        )

    def mb_thermal_coefficients(self, N, T):
        """MB equilibrium C_V, C_P, κ_T, B_P at (N, T).

        Closed form — no polylogs. Statistics-independent.

        Returns
        -------
        dict
            Keys: CV, CP, kappa_T, B_P.
        """
        return mb_thermal_coefficients_pure_geometry(
            self.s, N, T, self.volume_global, self.kB,
        )

    # ------------------------------------------------------------------
    # Initial-condition helper:  given (N0, T0, sign), find alpha_0
    # ------------------------------------------------------------------
    def solve_alpha0(
        self,
        N0: float,
        T0: float,
        sign: int,
        alpha_lo: float = -20.0,
        alpha_hi: float = -1e-3,
        dx: float = 1e-3,
    ) -> float:
        """Find alpha_0 = mu_0 / (kB T0) such that equilibrium_N matches N0.

        Uses the 1-variable Newton-Raphson with bracketing. Default scan
        window covers strongly non-degenerate (alpha << 0) through near-
        degenerate (alpha -> 0^-) regimes for bosons; fermions can have
        alpha > 0, in which case extend `alpha_hi` at the call site.

        Returns
        -------
        float
            alpha_0. Convert to mu_0 via mu_0 = alpha_0 * kB * T0.
        """
        def f(alpha):
            mu = alpha * self.kB * T0
            return float(mp.re(self.equilibrium_N(T0, mu, sign))) - N0

        def df(alpha):
            # Numerical derivative is fine here; this is a one-time
            # initialization call, not in the inner loop.
            h = max(abs(alpha) * 1e-7, 1e-10)
            return (f(alpha + h) - f(alpha - h)) / (2 * h)

        result = newton_raphson_1var(f, df, alpha_lo, alpha_hi, dx)
        if result is None:
            raise RuntimeError(
                f"Could not solve for alpha_0 with N0={N0}, T0={T0}, sign={sign} "
                f"in window [{alpha_lo}, {alpha_hi}]. Widen the search window."
            )
        return result

    # ------------------------------------------------------------------
    # Repr — useful for storage metadata and debugging
    # ------------------------------------------------------------------
    def describe(self) -> dict:
        """Return a JSON-serializable description for storage metadata."""
        return {
            "name": self.name,
            "s": float(self.s),
            "kB": float(self.kB),
            "trap_class": type(self).__name__,
            "cut_model": self.cut_model,
        }