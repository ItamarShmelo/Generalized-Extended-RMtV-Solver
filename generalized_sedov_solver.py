"""Self-similar adiabatic point explosion in a gas-radiation mixture: Sedov with radiation pressure.

An energy E released at r = 0 into a cold gas at rest with density rho0 r^(-omega),
with the pressure p + a T^4 / 3 and the internal energy e + a T^4 / rho of equilibrium radiation.
"""
import logging

# before numpy and scipy, see _generalized_rmtv_utils
from generalized_rmtv_solver import ODE_EVENT, ODE_FAILED, find_bracket, find_root, terminal_event

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import root_scalar

logger = logging.getLogger(__name__)

RTOL, ATOL = 1e-11, 1e-13

# Integrate from the shock at xi = 1 to XI_MIN, then match the central asymptote.
XI_MIN = 1e-8

# the integration stops at Delta_s / (1 - U)^2 = SONIC_TOL before the sonic line
SONIC_TOL = 1e-6

# scan grid of ln Pi for the bracket of the energy root, and its tolerance
LN_PI_GRID = np.linspace(-15., 45., 61)
LN_PI_XTOL = 1e-12


class Units:
    """cgs constants."""
    sigma_sb = 5.670374419e-5
    clight = 2.99792458e10
    arad = 4. * sigma_sb / clight


GEOMETRIES = {'planar': 1, 'cylindrical': 2, 'spherical': 3}

# solid angle of the geometry
A_N = {1: 1., 2: 2. * np.pi, 3: 4. * np.pi}

# attributes of the solver listed by parameter_table, with their meaning
PARAMETERS = (
    ('input', (
        ('n', 'geometry: 1 planar, 2 cylindrical, 3 spherical'),
        ('gamma', 'p = (gamma - 1) rho e'),
        ('cal_F', 'e = cal_F T^beta rho^(-mu)'),
        ('beta', 'temperature power of e'),
        ('mu', 'density power of e'),
        ('rho0', 'ambient density rho0 r^(-omega)'),
        ('E', 'explosion energy'),
        ('a', 'radiation constant'),
        ('c', 'speed of light (does not enter the solution)'),
    )),
    ('derived', (
        ('omega', 'ambient density power'),
        ('delta', 'R = zeta0 t^delta'),
        ('Gamma', 'p = Gamma T^beta rho^(1 - mu)'),
        ('q1', '(4 - beta) / beta'),
        ('q2', '(beta - 4 mu) / beta'),
        ('C1', 'a / Gamma^(4 / beta)'),
        ('nu0', '2 / (gamma - 1)'),
        ('U0', 'U at the radiation-dominated centre, 3/4'),
    )),
)


def parameter_table(solver):
    """The input and derived parameters of ``solver`` as a table."""
    names = [name for _, rows in PARAMETERS for name, _ in rows]
    meanings = [meaning for _, rows in PARAMETERS for _, meaning in rows]
    w_name = max(len('variable'), *map(len, names))
    w_value = 12
    w_meaning = max(len('meaning'), *map(len, meanings))

    def row(name, value, meaning):
        return f" {name:<{w_name}} | {value:>{w_value}} | {meaning}"

    rule = f"-{'-' * w_name}-+-{'-' * w_value}-+-{'-' * w_meaning}"
    lines = ['', 'Sedov point explosion with radiation pressure: parameters', rule,
             row('variable', 'value', 'meaning'), rule]
    for group, rows in PARAMETERS:
        lines += [group.capitalize().center(len(rule)).rstrip(), rule]
        lines += [row(name, f"{getattr(solver, name):.6g}", meaning) for name, meaning in rows]
        lines.append(rule)
    return '\n'.join(lines)


class GeneralizedSedovSolverError(RuntimeError):
    """The similarity solution cannot be computed for the given parameters."""


class GeneralizedSedovSolver:
    """Adiabatic point explosion in a gas-radiation mixture.

    With D/Dt = d/dt + u d/dr and div(f) = r^(1-n) d(r^(n-1) f)/dr, n = 1, 2, 3:
        D rho/Dt + rho div(u) = 0
        rho Du/Dt = -d(p + a T^4 / 3)/dr
        rho D(e + a T^4 / rho)/Dt + (p + a T^4 / 3) div(u) = 0
    with e = cal_F T^beta rho^(-mu) and p = (gamma - 1) rho e, into rho0 r^(-omega) with omega fixed by
    self-similarity. The shock is at xi = r / R = 1, R = zeta0 t^delta; front_radius is the shock radius,
    since there is no heat front.
    """

    def __init__(self, *, geometry, gamma, cal_F, beta, mu, rho0, E, a=Units.arad, c=Units.clight):
        """Set up the problem: check the parameters and compute the exponents and constants.

        Keyword arguments:
            geometry: 1, 2, 3 or 'planar', 'cylindrical', 'spherical'.
            gamma: Grueneisen coefficient, p = (gamma - 1) rho e.
            cal_F, beta, mu: internal energy coefficient and its temperature and density powers.
            rho0: ambient density coefficient.
            E: explosion energy (per unit length for n = 2, per unit area of the half-space for n = 1).
            a, c: radiation constant and speed of light (default cgs). c does not enter the solution.
        """
        if isinstance(geometry, str):
            if geometry not in GEOMETRIES:
                raise ValueError(f"geometry must be one of {list(GEOMETRIES)} or 1, 2, 3, got {geometry!r}")
            self.n = GEOMETRIES[geometry]
        elif geometry in (1, 2, 3):
            self.n = int(geometry)
        else:
            raise ValueError(f"geometry must be one of {list(GEOMETRIES)} or 1, 2, 3, got {geometry!r}")

        self.gamma = gamma
        self.cal_F = cal_F
        self.beta = beta
        self.mu = mu
        self.rho0 = rho0
        self.E = E
        self.a = a
        self.c = c

        for name in ('cal_F', 'beta', 'rho0', 'E', 'a', 'c'):
            if not getattr(self, name) > 0.:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if not gamma > 1.:
            raise ValueError(f"gamma must be > 1, got {gamma}")
        if not mu < 1.:
            raise ValueError(f"mu must be < 1, got {mu}")
        if not beta < 4.:
            raise ValueError(f"beta must be < 4 (q1 > 0), got {beta}")
        if not beta - 4. * mu > 0.:
            raise ValueError(f"beta - 4 mu must be positive (omega < n), got {beta - 4. * mu}")
        self._check_centre_parameters()

        n = self.n
        self.A_n = A_N[n]
        self.Gamma = (gamma - 1.) * cal_F
        self.omega = n * (4. - beta) / (4. * (1. - mu))
        self.delta = 2. / (n + 2. - self.omega)
        self.q1 = (4. - beta) / beta
        self.q2 = (beta - 4. * mu) / beta
        self.C1 = a / self.Gamma ** (4. / beta)
        self.nu0 = 2. / (gamma - 1.)

        # no diffusion: the opacity coefficient of the full problem is zero (cal_G = 0, Upsilon = 0) and
        # its exponents do not enter; there is no heat front ahead of the shock
        self.cal_G = 0.
        self.lam = 0.
        self.alpha = 0.
        self.xi_f = 1.

        # the radiation-dominated centre: U -> U0, and the slopes of ln G and ln Theta in ln xi
        self.U0 = 0.75
        self.lnG_slope0 = 3. * (n - self.omega)
        self.lnTheta_slope0 = -(2. - mu * self.omega) - mu * self.lnG_slope0
        logger.info(parameter_table(self))

        # the root: radiation number and L = zeta0 t^delta, and the solution of the shocked gas
        self.Pi = None
        self.zeta0 = None
        self.E_dimensionless = None
        self.shock = None
        self.solution = None

    def _check_centre_parameters(self):
        """The power-law central density must vanish for the radiation-dominated solution."""
        if not self.beta > 1. + 3. * self.mu:
            raise ValueError(f"beta must be > 1 + 3 mu (rho -> 0 at the centre), "
                             f"got beta - 1 - 3 mu = {self.beta - 1. - 3. * self.mu}")

    def P(self, xi, G, Theta, Pi=None):
        """Ratio a T^4 / p."""
        Pi = self.Pi if Pi is None else Pi
        return Pi * self.delta ** (2. * self.q1) * xi ** (2. * self.q1 / self.delta) * Theta ** self.q1 * G ** (-self.q2)

    def nu1_nu2(self, P):
        """nu1 and nu2 of the energy equation."""
        return 1. + 4. * P * (1. / 3. - self.mu / self.beta), self.nu0 + 8. * P / self.beta

    def sound_speed_squared(self, Theta, P):
        """Adiabatic sound speed squared of the gas-radiation mixture over (delta r / t)^2; the sonic line
        Delta_s = 0 is where it equals (1 - U)^2."""
        nu1, nu2 = self.nu1_nu2(P)
        return Theta * (1. - self.mu + (1. + 4. * P / (3. * self.beta)) * (self.mu + 2. * nu1 / nu2))

    def U_from_first_integral(self, P, Theta):
        """U in (0, 1) from the first integral at given P and Theta.

        f(U) = (1 - U) (U^2 / 2 + (nu0 / 2 + P) Theta) - U (1 + P / 3) Theta has f(0) > 0 > f(1) and
        decreases on [0, 1] for (nu0 / 2 + 1 + 4 P / 3) Theta > 1/6. Brent's method on the bracket [0, 1],
        elementwise for arrays.
        """
        P, Theta = np.asarray(P, dtype=float), np.asarray(Theta, dtype=float)

        if P.shape != Theta.shape:
            raise GeneralizedSedovSolverError(f"P and Theta have different shapes {P.shape} and {Theta.shape}")
        if not np.all((self.nu0 / 2. + 1. + 4. * P / 3.) * Theta > 1. / 6.):
            raise GeneralizedSedovSolverError(
                "(nu0 / 2 + 1 + 4 P / 3) Theta <= 1/6: U from the first integral may not be unique")

        def root_is_U(U, P, Theta):
            return (1. - U) * (U ** 2 / 2. + (self.nu0 / 2. + P) * Theta) - U * (1. + P / 3.) * Theta

        def root(P, Theta):
            solution = root_scalar(root_is_U, args=(P, Theta), bracket=(0., 1.), method='brentq',
                                   xtol=np.finfo(float).tiny, rtol=4. * np.finfo(float).eps)
            # root_scalar does not raise when the iteration does not converge
            if not solution.converged:
                raise GeneralizedSedovSolverError(f"U from the first integral does not converge: {solution.flag}")
            return solution.root

        # root_scalar is scalar-only: np.vectorize loops over the elements of arrays (profile evaluation); otypes
        # avoids an extra call to infer the output type, and [()] returns a float, not a 0-d array, for scalar
        # input (the ODE)
        return np.vectorize(root, otypes=[float])(P, Theta)[()]

    def state(self, xi, ln_P, ln_Theta, Pi=None):
        """U, G, Theta, P at xi from y = (ln P, ln Theta): U by the first integral, G by the definition of P."""
        Pi = self.Pi if Pi is None else Pi
        P, Theta = np.exp(ln_P), np.exp(ln_Theta)
        U = self.U_from_first_integral(P, Theta)
        ln_G = (np.log(Pi) + 2. * self.q1 * np.log(self.delta) + 2. * self.q1 / self.delta * np.log(xi)
                + self.q1 * ln_Theta - ln_P) / self.q2

        return U, np.exp(ln_G), Theta, P

    def ode(self, ln_xi, y, Pi):
        """d/d ln xi of y = (ln P, ln Theta), with U and G from state.

        U', (ln G)' and (ln Theta)' are those of the first-order system with W = 0, in which the energy
        equation gives Omega instead of W'; (ln P)' follows from the definition of P.
        """
        n, omega, delta, beta, mu = self.n, self.omega, self.delta, self.beta, self.mu
        U, G, Theta, P = self.state(np.exp(ln_xi), y[0], y[1], Pi)
        nu1, nu2 = self.nu1_nu2(P)

        g1 = -(n - omega) * U
        # h of the energy equation; s, c_U, c_G and g2s (g_2^s) of the momentum equation with Omega eliminated
        h = nu2 * (1. / delta - 1. + 0.5 * mu * omega * (1. - U)) - n * nu1 * U
        s = 2. * Theta * (beta + 4. * P / 3.) / (beta * nu2 * (1. - U))
        c_U = U - 1. + s * nu1
        c_G = (1. - mu) * Theta + 0.5 * s * mu * nu2 * (1. - U)
        g2s = U * (1. / delta - U) + (1. - mu) * omega * Theta + s * h

        # Cramer's rule with the determinant Delta_s, and beta Omega from the energy equation
        Delta_s = c_G - (U - 1.) * c_U
        dU = (c_G * g1 - (U - 1.) * g2s) / Delta_s
        dlnG = (g2s - c_U * g1) / Delta_s
        beta_Omega = (h - nu1 * dU - 0.5 * mu * nu2 * (1. - U) * dlnG) / (nu2 * (1. - U))
        dlnTheta = -2. - 2. * beta_Omega - mu * (dlnG - omega)
        dlnP = 2. * self.q1 / delta + self.q1 * dlnTheta - self.q2 * dlnG

        return [dlnP, dlnTheta]

    @terminal_event(description='the sonic line')
    def _sonic_event(self, ln_xi, y, Pi):
        """The shocked gas reaches Delta_s / (1 - U)^2 = SONIC_TOL, before the sonic line."""
        U, _, Theta, P = self.state(np.exp(ln_xi), y[0], y[1], Pi)
        return self.sound_speed_squared(Theta, P) / (1. - U) ** 2 - 1. - SONIC_TOL

    def shock_state(self, Pi):
        """The state behind the strong shock into the cold gas at xi = 1: U1, G1, Theta1, P1."""
        k0 = self.gamma / (self.gamma - 1.)

        def state(ln_P1):
            P1 = np.exp(ln_P1)
            k = (k0 + 4. * P1 / 3.) / (1. + P1 / 3.)
            x = 1. / (2. * k - 1.)
            return 1. - x, 1. / x, x * (1. - x) / (1. + P1 / 3.), P1

        def root_is_lnP1(ln_P1):
            _, G1, Theta1, _ = state(ln_P1)
            return (ln_P1 - np.log(Pi) - 2. * self.q1 * np.log(self.delta)
                    - self.q1 * np.log(Theta1) + self.q2 * np.log(G1))

        # root_is_lnP1 -> -inf for ln P1 -> -inf and ~ (1 + q1) ln P1 for ln P1 -> inf
        quantity = "P1 behind the shock"
        bracket = find_bracket(root_is_lnP1, np.log(Pi) - 50., np.log(Pi) + 50., quantity)
        ln_P1 = find_root(root_is_lnP1, bracket, quantity, xtol=1e-14, rtol=4. * np.finfo(float).eps)

        U1, G1, Theta1, P1 = state(ln_P1)
        return {
            'U1': U1,
            'G1': G1,
            'Theta1': Theta1,
            'P1': P1,
        }

    def J(self, xi, U, G, Theta, Pi=None):
        """Energy first integral with W = 0, divided by (1 - U) (U^2 / 2 + (nu0 / 2 + P) Theta)."""
        P = self.P(xi, G, Theta, Pi)
        flow = (1. - U) * (U ** 2 / 2. + (self.nu0 / 2. + P) * Theta)
        return (flow - U * Theta * (1. + P / 3.)) / flow

    def integrate(self, Pi):
        """Integrate the shocked gas from the shock to XI_MIN for the radiation number Pi.

        The first integral J = 0 is imposed exactly (U from U_from_first_integral): integrated as an ODE,
        an error in J grows like xi^(-n) towards the centre. Returns (shock state, solve_ivp result with
        dense output of (ln P, ln Theta), E_dimensionless). Raises GeneralizedSedovSolverError if the
        integration fails or reaches the sonic line.
        """
        shock = self.shock_state(Pi)
        U1, Theta1, P1 = shock['U1'], shock['Theta1'], shock['P1']

        if not self.sound_speed_squared(Theta1, P1) > (1. - U1) ** 2:
            raise GeneralizedSedovSolverError("the flow behind the shock is not subsonic")

        result = solve_ivp(self.ode, (0., np.log(XI_MIN)), [np.log(P1), np.log(Theta1)], args=(Pi,),
                           method='DOP853', rtol=RTOL, atol=ATOL, dense_output=True, events=[self._sonic_event])

        if result.status == ODE_FAILED:
            raise GeneralizedSedovSolverError(f"the integration of the shocked gas fails: {result.message}")
        if result.status == ODE_EVENT:
            raise GeneralizedSedovSolverError(
                f"the shocked gas reaches the sonic line at xi = {np.exp(result.t[-1]):.6g} for Pi = {Pi:.6g}")

        return shock, result, self._energy_integral(result, Pi)

    def _energy_integral(self, solution, Pi):
        """The dimensionless energy E_dimensionless = E / (rho0 zeta0^(2 / delta)) with xi_f = 1,
        A_n delta^2 / 2 int xi^(n + 1 - omega) G [U^2 + (nu0 + 2 P) Theta] dxi.

        By quadrature in ln xi over the dense output of the shocked gas down to XI_MIN; below XI_MIN the
        integrand in d ln xi is ~ xi^n (radiation-dominated centre), so that part is the integrand there
        divided by n.
        """
        def integrand(ln_xi):
            ln_P, ln_Theta = solution.sol(ln_xi)
            U, G, Theta, P = self.state(np.exp(ln_xi), ln_P, ln_Theta, Pi)
            return np.exp(ln_xi) ** (self.n + 2. - self.omega) * G * (U ** 2 + (self.nu0 + 2. * P) * Theta)

        ln_xi_min = solution.t[-1]
        E_shocked = quad(integrand, ln_xi_min, 0., epsabs=0., epsrel=1e-12, limit=1000)[0]
        E_centre = integrand(ln_xi_min) / self.n

        return self.A_n * self.delta ** 2 / 2. * (E_shocked + E_centre)

    def energy_residual(self, ln_Pi):
        """F(ln Pi), zero where Pi = C1 rho0^(-q2) zeta0^(2 q1 / delta) and E = rho0 zeta0^(2 / delta) E_dimensionless."""
        _, _, E_dimensionless = self.integrate(np.exp(ln_Pi))
        return (ln_Pi - np.log(self.C1 * self.rho0 ** (-self.q2))
                - self.q1 * np.log(self.E / (self.rho0 * E_dimensionless)))

    @staticmethod
    def _first_sign_change_bracket(values):
        """The first adjacent (ln Pi_a, ln Pi_b) of values, a list of (ln Pi, F) sorted in ln Pi, over which F
        changes sign, or None if there is none."""
        return next(((x0, x1) for (x0, f0), (x1, f1) in zip(values, values[1:]) if f0 * f1 <= 0.), None)

    def setup_solver(self, ln_Pi_grid=LN_PI_GRID):
        """Find Pi from the energy integral and set the root attributes; returns self.

        The residual is evaluated on ln_Pi_grid (increasing), and the root is refined in its first sign change
        there. Points where the integration fails are skipped.
        """
        values = []
        for ln_Pi in ln_Pi_grid:
            try:
                values.append((ln_Pi, self.energy_residual(ln_Pi)))
            except GeneralizedSedovSolverError as error:
                logger.info(f"ln Pi = {ln_Pi:.6g}: {error}")

        bracket = self._first_sign_change_bracket(values)
        if bracket is None:
            raise GeneralizedSedovSolverError(
                f"the energy residual does not change sign on the ln Pi grid, (ln Pi, F) = {values}")

        solution = root_scalar(self.energy_residual, bracket=bracket, method='brentq', xtol=LN_PI_XTOL)
        if not solution.converged:
            raise GeneralizedSedovSolverError(f"the root in ln Pi does not converge: {solution.flag}")

        self.set_root(np.exp(solution.root))

        return self

    def set_root(self, Pi):
        """Set Pi, zeta0, E_dimensionless, the shock state and the solution of the shocked gas for the radiation
        number Pi."""
        self.shock, self.solution, self.E_dimensionless = self.integrate(Pi)
        self.Pi = Pi
        self.zeta0 = (self.E / (self.rho0 * self.E_dimensionless)) ** (self.delta / 2.)

        logger.info(f"Pi = {Pi:.10g}, zeta0 = {self.zeta0:.10g}, E_dimensionless = {self.E_dimensionless:.10g}, "
                    f"P1 = {self.shock['P1']:.6g}")

    def assert_root_set(self):
        """Raise ValueError unless the root is set (setup_solver or set_root)."""
        if self.Pi is None or self.solution is None:
            raise ValueError("the solver is not set up: call setup_solver() first")

    def calculate_self_similar_profiles(self, xi_in):
        """U, G, Theta and P at xi = xi_in in [0, inf): the shocked gas for xi < 1, the ambient gas for xi > 1.

        Below XI_MIN, ln P and ln Theta are extended linearly in ln xi with their derivatives there (power
        laws of the centre). At xi = 0, U = U(XI_MIN), G = 0 and Theta = P = inf. Raises ValueError if xi_in
        is not 1d, finite and >= 0, or the solver is not set up.
        """
        self.assert_root_set()
        xi = np.array(xi_in, dtype=float)
        if xi.ndim != 1:
            raise ValueError(f"xi must be 1d, got ndim = {xi.ndim}")
        if np.any(xi < 0.) or not np.all(np.isfinite(xi)):
            raise ValueError("xi must be finite and >= 0")
        U = np.zeros_like(xi)
        G = np.ones_like(xi)
        Theta = np.zeros_like(xi)
        P = np.zeros_like(xi)

        ln_xi_min = self.solution.t[-1]
        y_min = self.solution.y[:, -1]
        dlnP, dlnTheta = self.ode(ln_xi_min, y_min, self.Pi)

        inner = (xi > 0.) & (xi <= 1.)
        if inner.any():
            ln_xi = np.log(xi[inner])
            ln_P, ln_Theta = self.solution.sol(np.maximum(ln_xi, ln_xi_min))

            below = ln_xi < ln_xi_min
            ln_P[below] = y_min[0] + dlnP * (ln_xi[below] - ln_xi_min)
            ln_Theta[below] = y_min[1] + dlnTheta * (ln_xi[below] - ln_xi_min)

            U[inner], G[inner], Theta[inner], P[inner] = self.state(xi[inner], ln_P, ln_Theta)

        centre = xi == 0.
        U[centre] = self.state(np.exp(ln_xi_min), y_min[0], y_min[1])[0]
        G[centre], Theta[centre], P[centre] = 0., np.inf, np.inf

        return {'U': U, 'G': G, 'Theta': Theta, 'P': P}

    def shock_radius(self, t):
        """The shock radius R = zeta0 t^delta at time t."""
        return self.zeta0 * t ** self.delta

    def front_radius(self, t):
        """The outer edge of the disturbed gas: the shock."""
        return self.shock_radius(t)

    def time_at_front_radius(self, front_radius):
        """The time at which the shock is at front_radius."""
        return (front_radius / self.zeta0) ** (1. / self.delta)

    def solve(self, r, t):
        """Physical profiles at the radii r and the time t.

        rho = rho0 r^(-omega) G, u = delta (r / t) U, p / rho = (delta r / t)^2 Theta,
        T = (rho^mu (p / rho) / Gamma)^(1 / beta). At r = 0 the density and the gas pressure are zero and
        the temperature is its finite limit, taken at XI_MIN.

        Returns:
            dict with density, velocity, pressure (gas), temperature, internal_energy (specific, e),
            radiation_energy_density (a T^4), radiation_pressure (a T^4 / 3) and radiation_flux (zero).
        """
        if not t > 0.:
            raise ValueError(f"t must be positive, got {t}")
        self.assert_root_set()
        r = np.array(r, dtype=float)
        R = self.shock_radius(t)
        profiles = self.calculate_self_similar_profiles(r / R)

        centre = r == 0.
        off_centre = np.logical_not(centre)

        density = np.zeros_like(r)
        p_over_rho = np.full_like(r, np.inf)

        density[off_centre] = self.rho0 * r[off_centre] ** (-self.omega) * profiles['G'][off_centre]
        p_over_rho[off_centre] = (self.delta * r[off_centre] / t) ** 2 * profiles['Theta'][off_centre]

        pressure = np.where(centre, 0., density * np.where(centre, 0., p_over_rho))
        temperature = np.empty_like(r)

        temperature[off_centre] = (density[off_centre] ** self.mu * p_over_rho[off_centre] / self.Gamma) ** (1. / self.beta)

        if centre.any():
            temperature[centre] = self.solve(np.array([XI_MIN * R]), t)['temperature'][0]

        radiation_energy_density = self.a * temperature ** 4

        return {
            'density': density,
            'velocity': self.delta * r / t * profiles['U'],
            'pressure': pressure,
            'temperature': temperature,
            'internal_energy': p_over_rho / (self.gamma - 1.),
            'radiation_energy_density': radiation_energy_density,
            'radiation_pressure': radiation_energy_density / 3.,
            'radiation_flux': np.zeros_like(r),
        }


class IdealGasAdiabaticSolver(GeneralizedSedovSolver):
    """Adiabatic gas-radiation blast with e = cal_F T and 1 < gamma < 4/3.

    At the centre the density vanishes as 1/ln(1/xi) and the temperature
    remains finite. The shock, inward integration and energy normalization
    follow the adiabatic gas-radiation solution.
    """

    def __init__(self, *, geometry, gamma, cal_F, rho0, E, a=Units.arad, c=Units.clight):
        if not all(np.isfinite(value) for value in (cal_F, rho0, E, a, c)):
            raise ValueError("cal_F, rho0, E, a and c must be finite.")
        super().__init__(geometry=geometry, gamma=gamma, cal_F=cal_F, beta=1., mu=0.,
                         rho0=rho0, E=E, a=a, c=c)

    def _check_centre_parameters(self):
        if not 1. < self.gamma < 4. / 3.:
            raise ValueError("The logarithmic radiation-dominated centre requires 1 < gamma < 4/3.")

    def _center_state(self, xi):
        """Return U, xi**(-omega) G, xi**2 Theta, and P below the cutoff."""
        ln_xi_min = self.solution.t[-1]
        ln_P_min, ln_Theta_min = self.solution.y[:, -1]
        P_min = np.exp(ln_P_min)
        scaled_theta_min = np.exp(ln_Theta_min + 2 * ln_xi_min)
        # On the ideal-gas branch P grows as ln(1/xi). Match it at the ODE cutoff.
        slope = 3 * self.n * (self.nu0 - 6) / 8
        with np.errstate(divide="ignore"):
            P = P_min + slope * (ln_xi_min - np.log(xi))

        inverse_P = 1 / P
        # Finite, uniform total pressure fixes the leading central temperature.
        scaled_theta = scaled_theta_min * ((1 + 3 / P_min) / (1 + 3 * inverse_P))**0.25
        scaled_density = self.Pi * self.delta**6 * scaled_theta**3 * inverse_P
        # The kinetic term is higher order in xi in the zero-flux relation.
        gas_energy_factor = self.nu0 / 2
        U = (1 + gas_energy_factor * inverse_P) / (4 / 3 + (gas_energy_factor + 1) * inverse_P)
        return U, scaled_density, scaled_theta, P

    def calculate_self_similar_profiles(self, xi_in):
        """Return U, G, Theta and P, matching the logarithmic solution below the ODE cutoff."""
        self.assert_root_set()
        xi = np.asarray(xi_in, dtype=float)
        xi_min = np.exp(self.solution.t[-1])
        center = (xi >= 0) & (xi < xi_min)
        profiles = super().calculate_self_similar_profiles(np.where(center, xi_min, xi))
        if np.any(center):
            x = xi[center]
            U, scaled_density, scaled_theta, P = self._center_state(x)
            profiles["U"][center] = U
            profiles["G"][center] = x**self.omega * scaled_density
            with np.errstate(divide="ignore", over="ignore"):
                profiles["Theta"][center] = scaled_theta / x**2
            profiles["P"][center] = P
        return profiles

    def solve(self, r, t):
        """Evaluate physical profiles, using finite variables near the center."""
        self.assert_root_set()
        if not t > 0:
            raise ValueError(f"t must be positive, got {t}")
        r = np.asarray(r, dtype=float)
        R = self.shock_radius(t)
        xi = r / R
        xi_min = np.exp(self.solution.t[-1])
        center = (xi >= 0) & (xi < xi_min)
        profiles = super().solve(np.where(center, xi_min * R, r), t)
        if np.any(center):
            U, scaled_density, scaled_theta, _ = self._center_state(xi[center])
            density = self.rho0 * R**(-self.omega) * scaled_density
            temperature = (self.delta * R / t)**2 * scaled_theta / self.Gamma
            radiation_energy = self.a * temperature**4
            profiles["density"][center] = density
            profiles["velocity"][center] = self.delta * r[center] / t * U
            profiles["temperature"][center] = temperature
            profiles["pressure"][center] = density * self.Gamma * temperature
            profiles["internal_energy"][center] = self.cal_F * temperature
            profiles["radiation_energy_density"][center] = radiation_energy
            profiles["radiation_pressure"][center] = radiation_energy / 3
        return profiles
