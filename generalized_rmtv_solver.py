"""Self-similar point explosion with equilibrium radiation diffusion, radiation energy and radiation pressure.

The Reinicke & Meyer-ter-Vehn (1991) point explosion with heat conduction, with the heat carried by
equilibrium radiation whose energy density a T^4 and pressure a T^4 / 3 enter the hydrodynamics.
"""
import functools
import logging
import math

# before numpy and scipy, see _generalized_rmtv_utils
from _generalized_rmtv_utils import stdout_redirected

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import root_scalar

logger = logging.getLogger(__name__)

# the integration starts in the heat-front layer at xi = (1 - FRONT_EPS) xi_f; U_f is searched in
# (0, U_F_MAX)
FRONT_EPS = 1e-10
U_F_MAX = 0.2

# the regular trajectory is unstable towards the centre, so the root b0 holds only for the
# integrator that found it
METHOD = 'LSODA'
RTOL, ATOL = 1e-12, 1e-14

# status of solve_ivp
ODE_FAILED, ODE_FINISHED, ODE_EVENT = -1, 0, 1

# the integration stops at Delta / (1 - U)^2 = -+SONIC_TOL before a sonic line, where the ODEs are
# singular
SONIC_TOL = 1e-4

# the shocked gas is integrated to SHOCKED_XI_END unless an event stops it, in the trials of the root
# finding and in the profiles: LSODA chooses its first step from the end, so both then take the same steps
SHOCKED_XI_END = 1e-7

# kinds of trials
TRIAL_PRECURSOR_SONIC = 'precursor sonic'
TRIAL_LOWER = 'lower'
TRIAL_UPPER = 'upper'
TRIAL_FAILED = 'failed'


def is_lower_or_upper(trial):
    """Whether the trial is lower or upper, i.e. it tells on which side of the root its b0 lies."""
    return trial['kind'] in (TRIAL_LOWER, TRIAL_UPPER)


# the two ends of the bracket of b0 agree in U to SWITCH_TOL down to xi_sw, searched on N_SWITCH points
# in ln xi
SWITCH_TOL = 1e-6
N_SWITCH = 6000

# default scan grids of the root finding, and the tolerance of the outer root in ln(xi_f - 1)
LN_B0_GRID = np.linspace(0., 30., 31)
XI_F_GRID = 1. + np.geomspace(0.05, 2., 12)
OUTER_XTOL = 1e-7


def terminal_event(event=None, *, description=None, direction=0.):
    """Decorator: solve_ivp stops at the first zero of event it crosses in direction.

    description says what the integration has reached, in error messages (default: the function
    name). direction is that of solve_ivp: +1 rising through zero, -1 falling, 0 either.
    Use as @terminal_event or @terminal_event(description='the sonic line', direction=1.).
    """
    def decorate(event):
        event.terminal = True
        event.direction = direction
        event.description = description or event.__name__
        return event

    return decorate if event is None else decorate(event)


def first_event(result, events):
    """The event that stopped the integration of solve_ivp, at ln xi = result.t[-1]."""
    for event, ln_xi in zip(events, result.t_events):
        if ln_xi.size and ln_xi[0] == result.t[-1]:
            return event


def integrate_ode(ode, region, ln_xi_span, y0, events):
    """Integrate dy/d ln xi = ode(ln_xi, y) over ln_xi_span = (ln_xi0, ln_xi_end) with solve_ivp.

    region names the integrated region in the error messages. events are terminal events of
    (ln_xi, y). Returns the result of solve_ivp, with the dense solution up to where the
    integration stopped, and the event that stopped it (None if it reached ln_xi_end).
    Raises ValueError if the integration fails.
    """
    with stdout_redirected():
        try:
            result = solve_ivp(ode, ln_xi_span, y0, method=METHOD, rtol=RTOL, atol=ATOL,
                               dense_output=True, events=events)
        except ValueError as error:
            # locating an event fails if the step size collapses to zero next to a sonic line
            raise ValueError(f"the integration of the {region} fails: {error}") from error

    if result.status == ODE_FAILED:
        raise ValueError(f"the integration of the {region} fails: {result.message}")

    event = first_event(result, events) if result.status == ODE_EVENT else None
    return result, event


def assert_no_event(region, result, event, ln_xi_end):
    """Raise ValueError if an event stopped the inward integration of region before ln_xi_end: the root
    attributes are not a root."""
    if event is not None and result.t[-1] > ln_xi_end:
        raise ValueError(f"the {region} reaches {event.description} at xi = {np.exp(result.t[-1]):.6g}: "
                         "the root attributes are not a solution")


class NoSignChangeError(ValueError):
    """The function of a root finding does not change sign over its bracket."""


def find_bracket(f, a, b, quantity, factor=2., maxiter=100):
    """A bracket (a, b') of a root of f, with b' = b factor^k the first for which f changes sign.

    quantity names the root in the error message. Raises NoSignChangeError if f does not change
    sign within maxiter widenings.
    """
    fa = f(a)
    for _ in range(maxiter):
        if fa * f(b) <= 0.:
            return a, b
        b *= factor
    raise NoSignChangeError(f"{quantity}: no sign change over [{a:.6g}, {b:.6g}]")


def find_root(f, bracket, quantity, **tolerances):
    """The root of f in bracket, by the Brent method of root_scalar.

    quantity names the root in the error messages. tolerances are xtol and rtol of root_scalar.
    Raises NoSignChangeError if f does not change sign over bracket (or is nan at an end),
    RuntimeError if Brent does not converge.
    """
    a, b = bracket
    fa, fb = f(a), f(b)
    if not fa * fb <= 0.:
        raise NoSignChangeError(f"{quantity}: no sign change over [{a:.6g}, {b:.6g}], "
                                f"f = {fa:.6g} and {fb:.6g}")
    solution = root_scalar(f, bracket=bracket, method='brentq', **tolerances)
    # root_scalar does not raise when the iteration does not converge
    if not solution.converged:
        raise RuntimeError(f"{quantity} does not converge: {solution.flag}")

    return solution.root


def find_root_newton(f, fprime, x0, tol=4. * np.finfo(float).eps, maxiter=50):
    """The root of f by Newton-Raphson from x0, with fprime the derivative of f, for scalar floats.

    Stops when a step is at most tol (1 + |x|). Raises RuntimeError if it does not converge in maxiter
    steps.
    """
    x = x0
    for _ in range(maxiter):
        step = f(x) / fprime(x)
        x -= step
        if abs(step) <= tol * (1. + abs(x)):
            return x
    raise RuntimeError(f"Newton-Raphson from x0 = {x0:.17g} does not converge in {maxiter} steps")


class Units:
    """cgs constants."""
    sigma_sb = 5.670374419e-5
    clight = 2.99792458e10
    arad = 4. * sigma_sb / clight


GEOMETRIES = {'planar': 1, 'cylindrical': 2, 'spherical': 3}

# solid angle of the geometry
A_N = {1: 1., 2: 2. * np.pi, 3: 4. * np.pi}


def ambient_density_exponent(n, beta, mu):
    """omega of the ambient density rho0 r^(-omega) fixed by self-similarity, n = 1, 2, 3 the geometry."""
    return n * (4. - beta) / (4. * (1. - mu))


def opacity_temperature_exponent(n, beta, mu, lam):
    """alpha of the opacity kappa_t = T^(-alpha) rho^(1 + lam) / cal_G fixed by self-similarity."""
    return 2. - 4. / n + (4. - beta) * (1. + 2. * lam) / (2. * (1. - mu))

# attributes of the solver listed by parameter_table, with their meaning
PARAMETERS = (
    ('input', (
        ('n', 'geometry: 1 planar, 2 cylindrical, 3 spherical'),
        ('gamma', 'p = (gamma - 1) rho e'),
        ('cal_F', 'e = cal_F T^beta rho^(-mu)'),
        ('beta', 'temperature power of e'),
        ('mu', 'density power of e'),
        ('cal_G', 'kappa_t = T^(-alpha) rho^(1 + lam) / cal_G'),
        ('lam', 'density power of kappa_t'),
        ('rho0', 'ambient density rho0 r^(-omega)'),
        ('E', 'explosion energy'),
        ('a', 'radiation constant'),
        ('c', 'speed of light'),
    )),
    ('derived', (
        ('omega', 'ambient density power'),
        ('alpha', 'temperature power of kappa_t'),
        ('delta', 'L = zeta0 t^delta'),
        ('Gamma', 'p = Gamma T^beta rho^(1 - mu)'),
        ('chi0', 'S = -chi0 T^(3 + alpha) rho^(-(1 + lam)) dT/dr'),
        ('q1', '(4 - beta) / beta'),
        ('q2', '(beta - 4 mu) / beta'),
        ('q3', '(4 + alpha - beta) / beta'),
        ('q4', 'mu (q3 + 1) - (1 + lam)'),
        ('C1', 'a / Gamma^(4 / beta)'),
        ('C2', 'chi0 / (beta Gamma^(q3 + 1))'),
        ('nu0', '2 / (gamma - 1)'),
        ('U0', 'U at the regular centre, omega / n'),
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
    lines = ['', 'RMtV point explosion with radiation pressure: parameters', rule,
             row('variable', 'value', 'meaning'), rule]
    for group, rows in PARAMETERS:
        lines += [group.capitalize().center(len(rule)).rstrip(), rule]
        lines += [row(name, f"{getattr(solver, name):.6g}", meaning) for name, meaning in rows]
        lines.append(rule)
    return '\n'.join(lines)


class GeneralizedRMtVSolver:
    """Point explosion with equilibrium radiation diffusion, radiation energy and radiation pressure.

    An energy E is released at t = 0 at r = 0 into a cold gas at rest with density rho0 r^(-omega).
    The heat is carried by equilibrium radiation, whose energy density a T^4 and pressure a T^4 / 3
    enter the hydrodynamics. With D/Dt = d/dt + u d/dr and div(f) = r^(1-n) d(r^(n-1) f)/dr,
    n = 1, 2, 3:
        D rho/Dt + rho div(u) = 0
        rho Du/Dt = -d(p + a T^4 / 3)/dr
        rho D(e + a T^4 / rho)/Dt + (p + a T^4 / 3) div(u) = -div(S)
        S = -c/(3 kappa_t) d(a T^4)/dr
    with e = cal_F T^beta rho^(-mu), p = (gamma - 1) rho e and kappa_t = T^(-alpha) rho^(1 + lam) / cal_G.
    """

    def __init__(self, *, geometry, gamma, cal_F, beta, mu, cal_G, lam, rho0, E,
                 a=Units.arad, c=Units.clight):
        """Set up the problem: check the parameters and compute the exponents and constants.

        The exponents omega and alpha are not inputs: self-similarity fixes them by the other
        parameters.

        Keyword arguments:
            geometry: 1, 2, 3 or 'planar', 'cylindrical', 'spherical'.
            gamma: Grueneisen coefficient, p = (gamma - 1) rho e.
            cal_F, beta, mu: internal energy coefficient and its temperature and density powers.
            cal_G, lam: opacity coefficient and density power.
            rho0: ambient density coefficient.
            E: explosion energy (per unit length for n = 2, per unit area of the half-space for n = 1).
            a, c: radiation constant and speed of light (default cgs).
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
        self.cal_G = cal_G
        self.lam = lam
        self.rho0 = rho0
        self.E = E
        self.a = a
        self.c = c

        for name in ('cal_F', 'beta', 'cal_G', 'rho0', 'E', 'a', 'c'):
            if not getattr(self, name) > 0.:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        if not gamma > 1.:
            raise ValueError(f"gamma must be > 1, got {gamma}")
        if not mu < 1.:
            raise ValueError(f"mu must be < 1 (positive isothermal sound speed), got {mu}")
        if not beta <= 4.:
            raise ValueError(f"beta must be <= 4 (omega >= 0), got {beta}")
        if not beta - 4. * mu > 0.:
            raise ValueError(f"beta - 4 mu must be positive (omega < n), got {beta - 4. * mu}")

        n = self.n
        self.A_n = A_N[n]

        self.Gamma = (gamma - 1.) * cal_F
        self.chi0 = 4. * a * c * cal_G / 3.

        self.omega = ambient_density_exponent(n, beta, mu)
        self.delta = 2. / (n + 2. - self.omega)
        self.alpha = opacity_temperature_exponent(n, beta, mu, lam)

        self.q1 = (4. - beta) / beta
        self.q2 = (beta - 4. * mu) / beta
        self.q3 = (4. + self.alpha - beta) / beta
        self.q4 = mu * (self.q3 + 1.) - (1. + lam)

        if not self.q3 > 0.:
            raise ValueError(f"q3 must be positive (heat-front layer), got q3={self.q3:g}")
        if np.isclose(self.q3, 0.5):
            raise ValueError("q3 = 1/2: b_0 does not determine zeta_0")

        self.C1 = a / self.Gamma ** (4. / beta)
        self.C2 = self.chi0 / (beta * self.Gamma ** (self.q3 + 1.))

        self.nu0 = 2. / (gamma - 1.)
        self.U0 = self.omega / n
        logger.info(parameter_table(self))

        # the root: heat-front position, conduction coefficient, L = zeta0 t^delta, radiation number
        # and the switch point to the centre series
        self.xi_f = None
        self.b0 = None
        self.zeta0 = None
        self.Pi = None
        self.xi_sw = None

        # set by _integrate_shocked_gas: the shocked gas has left the regular trajectory towards U -> 1
        # once U > U_upper
        self.U_upper = None

        # set by calculate_self_similar_profiles: the states ahead of and behind the shock, the
        # coefficients of the centre series, the function xi -> (U, G, Theta, W, P) of the series,
        # and its mismatch in U with the shocked gas at xi_sw
        self.shock = None
        self.centre_coefficients = None
        self.centre = None
        self.centre_mismatch = None

    def assert_root_set(self):
        """Raise ValueError unless the root attributes xi_f, b0, zeta0, Pi and xi_sw are set and in range."""
        missing = [name for name in ('xi_f', 'b0', 'zeta0', 'Pi', 'xi_sw') if getattr(self, name) is None]
        if missing:
            raise ValueError(f"the solver is not set up ({', '.join(missing)} not set): call setup_solver() first")
        if not self.xi_f > 1.:
            raise ValueError(f"xi_f must be > 1, got {self.xi_f}")
        if not self.b0 > 0.:
            raise ValueError(f"b0 must be positive, got {self.b0}")
        if not self.zeta0 > 0.:
            raise ValueError(f"zeta0 must be positive, got {self.zeta0}")
        if not self.Pi >= 0.:
            raise ValueError(f"Pi must be >= 0, got {self.Pi}")
        if not 0. < self.xi_sw < 1.:
            raise ValueError(f"xi_sw must be in (0, 1), got {self.xi_sw}")

    def P(self, xi, G, Theta):
        """Ratio a T^4 / p."""
        return (self.Pi * self.delta ** (2. * self.q1) * xi ** (2. * self.q1 / self.delta)
                * Theta ** self.q1 * G ** (-self.q2))

    def W(self, xi, U, G, Theta):
        """W from the energy first integral."""
        P = self.P(xi, G, Theta)
        return (1. - U) * (U ** 2 / (2. * Theta) + self.nu0 / 2. + P) - U * (1. + P / 3.)

    def Omega(self, xi, W, G, Theta):
        """Dimensionless temperature gradient -1/2 d ln T / d ln r."""
        conduction = self.b0 * xi ** ((2. * self.q3 - 1.) / self.delta) * G ** (self.q4 - 1.) * Theta ** self.q3
        return W / conduction

    def Delta(self, U, Theta):
        """Zero on the sonic lines."""
        return (1. - self.mu) * Theta - (U - 1.) ** 2

    def ode(self, ln_xi, y):
        """d/d ln xi of y = (U, ln G, ln Theta)."""
        U, lnG, lnTheta = y
        xi, G, Theta = np.exp(ln_xi), np.exp(lnG), np.exp(lnTheta)
        mu, omega, beta = self.mu, self.omega, self.beta

        P = self.P(xi, G, Theta)
        W = self.W(xi, U, G, Theta)
        Omega = self.Omega(xi, W, G, Theta)

        g1 = -(self.n - omega) * U
        g2 = U * (1. / self.delta - U) + Theta * ((1. - mu) * omega + 2. * (beta + 4. * P / 3.) * Omega)

        Delta = self.Delta(U, Theta)

        dU = ((1. - mu) * Theta * g1 - (U - 1.) * g2) / Delta
        dlnG = (g2 - (U - 1.) * g1) / Delta
        dlnTheta = -2. - 2. * beta * Omega - mu * (dlnG - omega)

        return [dU, dlnG, dlnTheta]

    def _sonic(self, y):
        """Delta / (1 - U)^2: negative where the flow is supersonic relative to the surface xi = const."""
        U, _, lnTheta = y
        return self.Delta(U, np.exp(lnTheta)) / (1. - U) ** 2

    @terminal_event(description='the sonic line')
    def _precursor_sonic_event(self, ln_xi, y):
        """The precursor reaches the sonic line."""
        return self._sonic(y) + SONIC_TOL

    @terminal_event(description='the lower sonic line')
    def _lower_sonic_event(self, ln_xi, y):
        """The shocked gas reaches the lower sonic line."""
        return self._sonic(y) - SONIC_TOL

    @terminal_event(description='U -> 1')
    def _upper_event(self, ln_xi, y):
        """The shocked gas goes to U -> 1, towards the upper sonic line."""
        return self.U_upper - y[0]

    @terminal_event(description='U < 0')
    def _inflow_event(self, ln_xi, y):
        """The shocked gas turns inwards, U < 0."""
        return y[0]

    @property
    def Pi_f(self):
        return self.Pi * self.delta ** (2. * self.q1) * self.xi_f ** (2. * self.q1 / self.delta)

    @property
    def b_f(self):
        return self.b0 * self.xi_f ** ((2. * self.q3 - 1.) / self.delta)

    def Theta_f(self, U_f):
        """Theta in the heat-front layer: ln Theta_f + ln(1 + P_f / 3) = ln r with r = U_f (1 - U_f),
        P_f = Pi_f Theta_f^q1 (1 - U_f)^q2, by Newton-Raphson in ln Theta_f from ln r. U_f is a scalar."""
        # math, not numpy: this runs at every node of the quadrature in I_f, and numpy is about 20 times
        # slower on scalars
        q1 = self.q1
        ln_r = math.log(U_f * (1. - U_f))
        Pi_f_1_minus_U_f_q2 = self.Pi_f * (1. - U_f) ** self.q2

        def P_f(lnTheta_f):
            return Pi_f_1_minus_U_f_q2 * math.exp(q1 * lnTheta_f)

        def root_is_lnTheta_f(lnTheta_f):
            return lnTheta_f + math.log1p(P_f(lnTheta_f) / 3.) - ln_r

        def derivative_of_root_is_lnTheta_f(lnTheta_f):
            P = P_f(lnTheta_f)
            return 1. + q1 * P / (3. + P)

        return math.exp(find_root_newton(f=root_is_lnTheta_f, fprime=derivative_of_root_is_lnTheta_f, x0=ln_r))

    def I_f(self, U_f):
        """The heat-front-layer integral of h(U) from 0 to U_f, with ln x = -b_f I_f(U_f) and x = xi / xi_f.

        In eta = (U / U_radiation)^q3 up to U_radiation = min(U_f, Pi_f^(-1/q1)), where P_f ~ Pi_f U^q1
        reaches one, and in ln U from there to U_f.
        """
        Pi_f, q3 = self.Pi_f, self.q3

        def h(U):
            Theta = self.Theta_f(U)
            P = Pi_f * Theta ** self.q1 * (1. - U) ** self.q2
            return ((1. - U) ** (-1. - self.q4) * Theta ** q3 * ((1. - U) ** 2 - (1. - self.mu) * Theta)
                    / ((self.beta + 4. * P / 3.) * ((self.nu0 + 2. * P) * Theta - U ** 2)))

        U_radiation = U_f
        if Pi_f > 0. and self.q1 > 0.:
            U_radiation = min(U_f, Pi_f ** (-1. / self.q1))

        def integrand_in_eta(eta):
            return h(U_radiation * eta ** (1. / q3)) * eta ** (1. / q3 - 1.)

        def integrand_in_ln_U(ln_U):
            U = math.exp(ln_U)
            return h(U) * U

        I_f = U_radiation / q3 * quad(integrand_in_eta, 0., 1., epsabs=0., epsrel=1e-12, limit=200)[0]
        if U_radiation < U_f:
            I_f += quad(integrand_in_ln_U, math.log(U_radiation), math.log(U_f), epsabs=0., epsrel=1e-12,
                        limit=200)[0]
        return I_f

    def _front_layer_is_sonic(self, x):
        """Whether the heat-front layer turns sonic before x = xi / xi_f: b_f I_f(U_F_MAX) < -ln x."""
        return self.b_f * self.I_f(U_F_MAX) + np.log(x) < 0.

    def U_f(self, x):
        """U in the heat-front layer at x = xi / xi_f < 1."""
        if self._front_layer_is_sonic(x):
            raise ValueError(f"the heat-front layer becomes sonic before x = {x}")

        b_f, lnx = self.b_f, np.log(x)

        def root_is_U_f(U_f):
            return b_f * self.I_f(U_f) + lnx

        return find_root(root_is_U_f, (1e-300, U_F_MAX), f"U_f at x = {x}", xtol=1e-300, rtol=1e-14)

    def front_state(self, x):
        """U, G, Theta, W and P in the heat-front layer at x = xi / xi_f < 1."""
        U_f = self.U_f(x)
        G_f = 1. / (1. - U_f)
        Theta_f = self.Theta_f(U_f)
        P_f = self.Pi_f * Theta_f ** self.q1 * (1. - U_f) ** self.q2
        W_f = (1. - U_f) * ((self.nu0 + 2. * P_f) * Theta_f - U_f ** 2) / (2. * Theta_f)

        return U_f, G_f, Theta_f, W_f, P_f

    def G1(self, U2, G2, Theta2):
        """G behind the isothermal shock at xi = 1: phi = (1 - U2)^2 / Theta2 with G1 > G2,
        phi = (G1 / G2) ((G1 / G2)^(1 - mu) - 1) / (G1 / G2 - 1)."""
        phi_2 = (1. - U2) ** 2 / Theta2
        if not phi_2 > 1. - self.mu:
            raise ValueError(f"no compressive shock: (1 - U2)^2 / Theta2 = {phi_2} <= 1 - mu")

        # phi in ln(G1 / G2); expm1 keeps it accurate as G1 / G2 -> 1
        def root_is_ln_G1_over_G2(ln_G1_over_G2):
            return (np.exp(ln_G1_over_G2) * np.expm1((1. - self.mu) * ln_G1_over_G2) / np.expm1(ln_G1_over_G2)
                    - phi_2)

        quantity = "G1 behind the shock"
        bracket = find_bracket(root_is_ln_G1_over_G2, 1e-300, 1., quantity)

        return G2 * np.exp(find_root(root_is_ln_G1_over_G2, bracket, quantity, xtol=1e-15))

    def U1(self, U2, G2, G1):
        """U behind the isothermal shock at xi = 1, from mass conservation: G1 (1 - U1) = G2 (1 - U2)."""
        return 1. - G2 / G1 * (1. - U2)

    def Theta1(self, G2, Theta2, G1):
        """Theta behind the isothermal shock at xi = 1, from the continuity of T: Theta1 G1^mu = Theta2 G2^mu."""
        return (G2 / G1) ** self.mu * Theta2

    def behind_shock_state(self, U2, G2, Theta2):
        """U, G and Theta behind the isothermal shock at xi = 1, from U2, G2 and Theta2 ahead of it."""
        G1 = self.G1(U2, G2, Theta2)
        U1 = self.U1(U2, G2, G1)
        Theta1 = self.Theta1(G2, Theta2, G1)

        return U1, G1, Theta1

    def _integrate_precursor(self):
        """Integrate the precursor from the heat-front layer at xi_star = (1 - FRONT_EPS) xi_f to the shock.

        Returns the result of solve_ivp and the event that stopped it (the sonic line), or None.
        """
        xi_star = (1. - FRONT_EPS) * self.xi_f
        U, G, Theta, _, _ = self.front_state(1. - FRONT_EPS)
        return integrate_ode(self.ode, 'precursor', (np.log(xi_star), 0.), [U, np.log(G), np.log(Theta)],
                             [self._precursor_sonic_event])

    def _integrate_shocked_gas(self, U1, G1, Theta1, ln_xi_end):
        """Integrate the shocked gas from behind the shock to ln_xi_end.

        Returns the result of solve_ivp and the event that stopped it (the lower sonic line, U -> 1 or
        U < 0), or None.
        """
        # U has no interior maximum on the regular trajectory (observed), so U <= max(U0, U1) there and a
        # trajectory above U_upper has left it
        self.U_upper = max(0.5 * (1. + self.U0), 0.5 * (1. + U1))
        return integrate_ode(self.ode, 'shocked gas', (0., ln_xi_end), [U1, np.log(G1), np.log(Theta1)],
                             [self._lower_sonic_event, self._upper_event, self._inflow_event])

    def zeta0_from_b0(self, b0):
        """zeta0 of L = zeta0 t^delta fixed by b0 = 2 beta delta^(2 q3 - 1) C2 rho0^(q4 - 1) zeta0^((2 q3 - 1) / delta)."""
        Upsilon = b0 / (2. * self.beta * self.delta ** (2. * self.q3 - 1.))
        zeta0_2_over_delta = (Upsilon / (self.C2 * self.rho0 ** (self.q4 - 1.))) ** (1. / (self.q3 - 0.5))
        return zeta0_2_over_delta ** (self.delta / 2.)

    def Pi_from_zeta0(self, zeta0):
        """Pi = C1 rho0^(-q2) zeta0^(2 q1 / delta)."""
        return self.C1 / self.rho0 ** self.q2 * zeta0 ** (2. * self.q1 / self.delta)

    def _set_root_attributes(self, xi_f, b0):
        """Set the root attributes to xi_f and b0, with zeta0 and Pi fixed by b0, and clear xi_sw."""
        self.xi_f = xi_f
        self.b0 = b0
        self.zeta0 = self.zeta0_from_b0(b0)
        self.Pi = self.Pi_from_zeta0(self.zeta0)
        self.xi_sw = None

    def _integrate_and_classify(self, xi_f, ln_b0):
        """One trial of the root finding: integrate from the heat front through the shock towards the centre.

        Sets the root attributes to the trial. Returns a dict with ln_b0, the kind of the trial and the
        solve_ivp results of the precursor and of the shocked gas (None where not integrated). The kind is
            TRIAL_PRECURSOR_SONIC: the heat-front layer or the precursor reaches the sonic line,
            TRIAL_UPPER: the shocked gas goes to U -> 1,
            TRIAL_LOWER: the shocked gas reaches the lower sonic line or U < 0,
            TRIAL_FAILED: an integration fails.
        A shocked gas that reaches SHOCKED_XI_END is upper or lower by the sign of U - U0 there.
        """
        self._set_root_attributes(xi_f, np.exp(ln_b0))
        trial = {
            'ln_b0': ln_b0,
            'kind': TRIAL_PRECURSOR_SONIC,
            'precursor': None,
            'shocked': None,
        }

        def report_failed(error):
            logger.debug(f"trial xi_f = {xi_f:.10g}, ln b0 = {ln_b0:.10g}: {error}")
            trial['kind'] = TRIAL_FAILED
            return trial

        if self._front_layer_is_sonic(1. - FRONT_EPS):
            return trial

        try:
            precursor, event = self._integrate_precursor()
        except ValueError as error:
            return report_failed(error)

        trial['precursor'] = precursor

        if event is not None:
            return trial

        U2, lnG2, lnTheta2 = precursor.y[:, -1]
        U1, G1, Theta1 = self.behind_shock_state(U2, np.exp(lnG2), np.exp(lnTheta2))

        try:
            shocked, event = self._integrate_shocked_gas(U1, G1, Theta1, np.log(SHOCKED_XI_END))
        except ValueError as error:
            return report_failed(error)

        trial['shocked'] = shocked

        if event is None:
            # the slow approach U - U0 ~ xi^(-n) to the centre
            trial['kind'] = TRIAL_UPPER if shocked.y[0, -1] > self.U0 else TRIAL_LOWER
        elif event == self._upper_event:
            trial['kind'] = TRIAL_UPPER
        else:
            trial['kind'] = TRIAL_LOWER

        return trial

    def _bisect_b0(self, xi_f, a, b, maxiter=200, history=None):
        """Bisect in ln b0 between the lower or upper trials a and b until the midpoint of their ln b0 rounds to
        one of them, i.e. they are one unit in the last place apart. Returns the (lower, upper) end trials.
        If history is a list, the midpoint trials are appended to it.

        Raises RuntimeError if a midpoint trial is neither lower nor upper, or after maxiter steps.
        """
        for _ in range(maxiter):
            ln_b0 = a['ln_b0'] + 0.5 * (b['ln_b0'] - a['ln_b0'])
            if ln_b0 in (a['ln_b0'], b['ln_b0']):
                return (a, b) if a['kind'] == TRIAL_LOWER else (b, a)

            trial = self._integrate_and_classify(xi_f, ln_b0)
            if history is not None:
                history.append(trial)
            if not is_lower_or_upper(trial):
                raise RuntimeError(f"the bisection of b0 at xi_f = {xi_f:.10g} meets a {trial['kind']} trial at "
                                   f"ln b0 = {ln_b0:.17g}")
            if trial['kind'] == a['kind']:
                a = trial
            else:
                b = trial

        raise RuntimeError(f"the bisection of b0 at xi_f = {xi_f:.10g} does not converge in {maxiter} steps")

    @staticmethod
    def _first_lower_upper_bracket(trials):
        """The first adjacent lower and upper trials of trials (sorted in ln b0), skipping the precursor-sonic
        and failed ones, or None if there are none."""
        sides = list(filter(is_lower_or_upper, trials))
        for a, b in zip(sides, sides[1:]):
            if a['kind'] != b['kind']:
                return a, b
        return None

    def _find_b0(self, xi_f, ln_b0_grid):
        """The root b0 of the regular centre at xi_f, and the switch point xi_sw.

        Scans ln_b0_grid (increasing) for the first adjacent lower and upper trials, ignoring the
        precursor-sonic and failed ones, and bisects between them.

        Returns:
            dict with b0 and xi_sw, and the lower and upper end trials (b0 is that of the lower end), or
            None if ln_b0_grid has no adjacent lower and upper trials.

        Raises:
            RuntimeError: from the bisection.
        """
        ln_b0_grid = np.asarray(ln_b0_grid, dtype=float)
        trials = [self._integrate_and_classify(xi_f, ln_b0) for ln_b0 in ln_b0_grid]
        kinds = [trial['kind'] for trial in trials]

        logger.debug(f"trials at xi_f = {xi_f:.10g}: (ln b0, kind) = {list(zip(ln_b0_grid.tolist(), kinds))}")

        bracket = self._first_lower_upper_bracket(trials)
        if bracket is None:
            logger.info(f"no lower and upper trials of b0 at xi_f = {xi_f:.10g}: "
                        f"(ln b0, kind) = {list(zip(ln_b0_grid.tolist(), kinds))}")
            return None

        lower, upper = self._bisect_b0(xi_f, *bracket)
        return {
            'b0': np.exp(lower['ln_b0']),
            'xi_sw': self._switch_point(lower, upper),
            'lower': lower,
            'upper': upper,
        }

    @staticmethod
    def _switch_point(trial_a, trial_b):
        """The switch point xi_sw: the two trials agree in U to SWITCH_TOL from the shock down to xi_sw.

        If they agree down to where the first of them stops, xi_sw is just above that point.
        Raises ValueError if they differ already at the shock.
        """
        shocked_a, shocked_b = trial_a['shocked'], trial_b['shocked']
        ln_xi = np.linspace(0., max(shocked_a.t[-1], shocked_b.t[-1]), N_SWITCH)
        apart = np.abs(shocked_a.sol(ln_xi)[0] - shocked_b.sol(ln_xi)[0]) > SWITCH_TOL
        if apart[0]:
            raise ValueError("the two trials differ in U already behind the shock")

        i = np.argmax(apart) if apart.any() else N_SWITCH - 1
        return np.exp(ln_xi[i - 1])

    def _centre_energy_integral(self, shocked):
        """The centre part of int xi^(n + 1 - omega) G [U^2 + (nu0 + 2 P) Theta] dxi, below xi_sw.

        U^2 G ~ xi^omega is of order xi_sw^2 against (nu0 + 2 P) Theta G ~ xi^(omega - 2), so only
        the thermal and radiation part of the centre series is kept. The amplitudes are fitted to the
        shocked gas at xi_sw. Uses the root attribute xi_sw.
        """
        _, lnG_sw, lnTheta_sw = shocked.sol(np.log(self.xi_sw))
        c = self._calculate_centre_series_coefficients(np.exp(lnG_sw), np.exp(lnTheta_sw))
        return c['G0'] * c['Theta0'] * (self.nu0 + 2. * c['Pc']) * self.xi_sw ** self.n / self.n

    def _energy_integral(self, precursor, shocked):
        """The dimensionless energy E_dimensionless = E / (rho0 zeta0^(2 / delta)) of the energy integral,
        A_n delta^2 / 2 int xi^(n + 1 - omega) G [U^2 + (nu0 + 2 P) Theta] dxi.

        By quadrature in ln xi over the dense solutions of the precursor and of the shocked gas down to
        xi_sw, plus the centre series below xi_sw. The heat-front layer is neglected. Uses the root
        attributes, xi_sw included.
        """
        def integrand(ln_xi, sol):
            U, lnG, lnTheta = sol(ln_xi)
            xi, G, Theta = np.exp(ln_xi), np.exp(lnG), np.exp(lnTheta)
            P = self.P(xi, G, Theta)
            return xi ** (self.n + 2. - self.omega) * G * (U ** 2 + (self.nu0 + 2. * P) * Theta)

        def integral(sol, ln_xi_a, ln_xi_b):
            return quad(integrand, ln_xi_a, ln_xi_b, args=(sol,), epsabs=0., epsrel=1e-10, limit=1000)[0]

        ln_xi_sw = np.log(self.xi_sw)
        E_precursor = integral(precursor.sol, 0., precursor.t[0])
        E_shocked = integral(shocked.sol, ln_xi_sw, 0.)
        E_centre = self._centre_energy_integral(shocked)

        return self.A_n * self.delta ** 2 / 2. * (E_precursor + E_shocked + E_centre)

    def _find_b0_and_energy(self, xi_f, ln_b0_grid):
        """b0 and xi_sw at xi_f from _find_b0, then the dimensionless energy and the energy condition
        Z = ln(rho0 zeta0^(2 / delta) E_dimensionless / E).

        Returns a dict with xi_f, b0, zeta0, Pi, xi_sw, E_dimensionless and Z, or None if ln_b0_grid has no
        bracket of b0 at xi_f.
        """
        logger.info(f"calculating b0 (for xi_f={xi_f:.10g})...")
        inner = self._find_b0(xi_f, ln_b0_grid)
        if inner is None:
            return None

        self._set_root_attributes(xi_f, inner['b0'])
        self.xi_sw = inner['xi_sw']
        lower = inner['lower']
        E_dimensionless = self._energy_integral(lower['precursor'], lower['shocked'])
        Z = np.log(self.rho0 * self.zeta0 ** (2. / self.delta) * E_dimensionless / self.E)

        logger.info(f"found b0={self.b0:.15g}, xi_sw={self.xi_sw:.6g}, "
                    f"E_dimensionless={E_dimensionless:.10g}, Z={Z:.6g}")

        return {
            'xi_f': xi_f,
            'b0': self.b0,
            'zeta0': self.zeta0,
            'Pi': self.Pi,
            'xi_sw': self.xi_sw,
            'E_dimensionless': E_dimensionless,
            'Z': Z,
        }

    def setup_solver(self, xi_f_grid=XI_F_GRID, ln_b0_grid=LN_B0_GRID):
        """Set up the solver: calculate the root attributes xi_f, b0, zeta0, Pi and xi_sw of the explosion
        energy E. Call it once before solve and calculate_self_similar_profiles.

        Arguments:
            xi_f_grid, ln_b0_grid: the scan grids of the root finding, see _calculate_root.

        Returns:
            self, with the root attributes set.

        Raises:
            NoSignChangeError, RuntimeError: from _calculate_root.
        """
        logger.info("setting up the solver...")
        self._calculate_root(xi_f_grid=xi_f_grid, ln_b0_grid=ln_b0_grid)
        return self

    def _calculate_root(self, xi_f_grid=XI_F_GRID, ln_b0_grid=LN_B0_GRID):
        """Calculate the root attributes xi_f, b0, zeta0, Pi and xi_sw of the explosion energy E.

        For each trial xi_f, b0 is the root of the regular centre, bracketed on ln_b0_grid and bisected
        to one unit in the last place of ln b0. xi_f is then the root of the energy condition
        Z(xi_f) = ln(rho0 zeta0^(2 / delta) E_dimensionless / E) = 0, by Brent in ln(xi_f - 1), bracketed by
        the first sign change of Z on xi_f_grid.

        Each Z costs a scan of ln_b0_grid and about 50 bisection steps, a few seconds each at the
        default grids; narrow grids around the root save most of it.

        Arguments:
            xi_f_grid: increasing trial xi_f > 1 for the bracket of xi_f; two points make a bracket.
            ln_b0_grid: increasing trial ln b0 for the bracket of b0.

        Raises:
            NoSignChangeError: if xi_f_grid has no sign change of Z, or ln_b0_grid has no bracket of b0 at an
            xi_f of the Brent iteration.
            RuntimeError: from the bisection of b0 or if Brent does not converge.
        """
        # cached by s = ln(xi_f - 1), so that the sign check of find_root, Brent and the root do not repeat
        # the root finding of b0 at the same xi_f
        @functools.cache
        def find_b0_and_energy_at(s):
            return self._find_b0_and_energy(1. + np.exp(s), ln_b0_grid)

        def root_is_ln_xi_f_minus_1(s): # s = ln(xi_f - 1)
            result = find_b0_and_energy_at(s)
            if result is None:
                raise NoSignChangeError(f"b0: no bracket on ln_b0_grid at xi_f = {1. + np.exp(s):.10g}")
            return result['Z']

        def Z_or_nan(s):
            result = find_b0_and_energy_at(s)
            return np.nan if result is None else result['Z']

        s_grid = np.log(np.asarray(xi_f_grid, dtype=float) - 1.)
        Z_grid = [Z_or_nan(s) for s in s_grid]

        logger.info(f"Z on the xi_f grid: {list(zip(xi_f_grid, Z_grid))}")

        bracket = next(((s_a, s_b) for s_a, s_b, Z_a, Z_b in zip(s_grid, s_grid[1:], Z_grid, Z_grid[1:])
                        if Z_a * Z_b <= 0.), None)
        if bracket is None:
            raise NoSignChangeError(f"Z: no sign change on xi_f_grid, (xi_f, Z) = {list(zip(xi_f_grid, Z_grid))}")

        s = find_root(root_is_ln_xi_f_minus_1, bracket, "xi_f", xtol=OUTER_XTOL)

        result = find_b0_and_energy_at(s)
        self._set_root_attributes(result['xi_f'], result['b0'])

        self.xi_sw = result['xi_sw']

        logger.info(f"root: xi_f={self.xi_f:.15g}, b0={self.b0:.15g}, zeta0={self.zeta0:.15g}, "
                    f"Pi={self.Pi:.15g}, xi_sw={self.xi_sw:.6g}, Z={result['Z']:.3g}")

    def _centre_coefficients_from_amplitudes(self, G0, Theta0):
        """The coefficients of the centre series for the amplitudes G0 and Theta0."""
        U0 = self.U0
        Pc = self.Pi * self.delta ** (2. * self.q1) * Theta0 ** self.q1 * G0 ** (-self.q2)
        W0 = self.nu0 / 2. * (1. - U0) - U0 + Pc * (1. - 4. * U0 / 3.)
        Y0 = self.b0 * G0 ** (self.q4 - 1.) * Theta0 ** self.q3
        a1 = ((U0 * (1. / self.delta - U0) / Theta0 + 2. * (self.beta + 4. * Pc / 3.) * W0 / Y0)
              / (2. * (1. - self.mu)))
        b1 = -self.mu * a1 - self.beta * W0 / Y0
        u1 = 2. * (1. - U0) / (self.n + 2.) * a1

        return {
            'U0': U0,
            'G0': G0,
            'Theta0': Theta0,
            'Pc': Pc,
            'W0': W0,
            'Y0': Y0,
            'a1': a1,
            'b1': b1,
            'u1': u1,
        }

    def _centre_amplitudes_from_coefficients(self, a1, b1, G_sw, Theta_sw):
        """The amplitudes G0 and Theta0 of the centre series with coefficients a1 and b1 whose G and
        Theta are G_sw and Theta_sw at xi_sw."""
        xi_sw = self.xi_sw
        G0 = xi_sw ** (-self.omega) * G_sw / (1. + a1 * xi_sw ** 2)
        Theta0 = xi_sw ** 2 * Theta_sw / (1. + b1 * xi_sw ** 2)
        return G0, Theta0

    def _calculate_centre_series_coefficients(self, G_sw, Theta_sw, maxiter=100, rtol=1e-14):
        """The coefficients of the centre series whose G and Theta are G_sw and Theta_sw at xi_sw.

        The amplitudes G0 and Theta0 fitted at xi_sw depend on a1 and b1, which depend on G0 and
        Theta0; iterate from a1 = b1 = 0. Raises RuntimeError if this does not converge.
        """
        G0, Theta0 = self._centre_amplitudes_from_coefficients(0., 0., G_sw, Theta_sw)
        for _ in range(maxiter):
            coefficients = self._centre_coefficients_from_amplitudes(G0, Theta0)
            G0_new, Theta0_new = self._centre_amplitudes_from_coefficients(coefficients['a1'], coefficients['b1'],
                                                                           G_sw, Theta_sw)

            if abs(G0_new / G0 - 1.) < rtol and abs(Theta0_new / Theta0 - 1.) < rtol:
                return self._centre_coefficients_from_amplitudes(G0_new, Theta0_new)

            G0, Theta0 = G0_new, Theta0_new

        raise RuntimeError(f"the centre series does not converge in {maxiter} iterations")

    def _get_centre_state_function(self, coefficients):
        """The function xi -> (U, G, Theta, W, P) of the centre series, for 0 <= xi < xi_sw."""
        U0, G0, Theta0 = coefficients['U0'], coefficients['G0'], coefficients['Theta0']
        u1, a1, b1 = coefficients['u1'], coefficients['a1'], coefficients['b1']

        def centre(xi):
            xi = np.atleast_1d(np.asarray(xi, dtype=float))
            U = U0 + u1 * xi ** 2
            G = G0 * xi ** self.omega * (1. + a1 * xi ** 2)
            # the limits at xi = 0
            Theta = np.full_like(xi, np.inf)
            W = np.full_like(xi, coefficients['W0'])
            P = np.full_like(xi, coefficients['Pc'])

            off_centre = xi > 0.
            xi_off = xi[off_centre]
            Theta[off_centre] = Theta0 * xi_off ** (-2.) * (1. + b1 * xi_off ** 2)
            W[off_centre] = self.W(xi_off, U[off_centre], G[off_centre], Theta[off_centre])
            P[off_centre] = self.P(xi_off, G[off_centre], Theta[off_centre])

            return U, G, Theta, W, P

        return centre

    def calculate_self_similar_profiles(self, xi_in):
        """Similarity profiles at xi = r / R, R the shock radius, for the root set in the attributes.

        The profiles are
            G = rho / (rho0 r^(-omega)),
            U = u / (delta r / t),
            Theta = (p / rho) / (delta r / t)^2,
            W = S / (p delta r / t),
            P = a T^4 / p.

        Sets self.shock, self.centre_coefficients, self.centre and self.centre_mismatch.

        Arguments:
            xi_in: 1d array-like of xi >= 0, in any order.

        Returns:
            dict with U, G, Theta, W and P, each a 1d array of the length of xi_in (Theta = inf at xi = 0).

        Raises:
            ValueError: if xi_in is not 1d, finite and >= 0, or the solver is not set up (setup_solver), or
            the root attributes are not a root.
        """
        self.assert_root_set()

        xi = np.array(xi_in, dtype=float)
        if xi.ndim != 1:
            raise ValueError(f"xi must be 1d, got ndim = {xi.ndim}")
        if np.any(xi < 0.) or not np.all(np.isfinite(xi)):
            raise ValueError("xi must be finite and >= 0")

        result = {name: np.empty_like(xi) for name in ('U', 'G', 'Theta', 'W', 'P')}

        def fill_profiles(mask, U, G, Theta, W, P):
            for name, value in zip(('U', 'G', 'Theta', 'W', 'P'), (U, G, Theta, W, P)):
                result[name][mask] = value

        def fill_profiles_from_ode(mask, sol):
            if not mask.any():
                return
            U, lnG, lnTheta = sol(np.log(xi[mask]))
            G, Theta = np.exp(lnG), np.exp(lnTheta)
            fill_profiles(mask, U, G, Theta, self.W(xi[mask], U, G, Theta), self.P(xi[mask], G, Theta))

        xi_star = (1. - FRONT_EPS) * self.xi_f

        # ambient gas
        fill_profiles(xi >= self.xi_f, 0., 1., 0., 0., 0.)

        # heat-front layer
        mask = (xi > xi_star) & (xi < self.xi_f)
        front_state = np.vectorize(self.front_state, otypes=[float] * 5)
        fill_profiles(mask, *front_state(xi[mask] / self.xi_f))

        # precursor, from the heat-front layer to the shock
        precursor, event = self._integrate_precursor()
        assert_no_event('precursor', precursor, event, 0.)

        fill_profiles_from_ode((xi >= 1.) & (xi <= xi_star), precursor.sol)

        # isothermal shock at xi = 1
        U2, lnG2, lnTheta2 = precursor.y[:, -1]
        G2, Theta2 = np.exp(lnG2), np.exp(lnTheta2)
        U1, G1, Theta1 = self.behind_shock_state(U2, G2, Theta2)
        self.shock = {
            'U2': U2,
            'G2': G2,
            'Theta2': Theta2,
            'U1': U1,
            'G1': G1,
            'Theta1': Theta1,
        }

        # shocked gas, from the shock to xi_sw; a trajectory one unit in the last place of b0 from the
        # regular one leaves it below xi_sw
        ln_xi_sw = np.log(self.xi_sw)
        shocked, event = self._integrate_shocked_gas(U1, G1, Theta1, min(ln_xi_sw, np.log(SHOCKED_XI_END)))
        assert_no_event('shocked gas', shocked, event, ln_xi_sw)

        fill_profiles_from_ode((xi >= self.xi_sw) & (xi < 1.), shocked.sol)

        # centre series
        U_sw, lnG_sw, lnTheta_sw = shocked.sol(ln_xi_sw)
        self.centre_coefficients = self._calculate_centre_series_coefficients(np.exp(lnG_sw), np.exp(lnTheta_sw))
        self.centre = self._get_centre_state_function(self.centre_coefficients)
        # the distance of the shocked gas from the regular trajectory, in U at xi_sw
        self.centre_mismatch = U_sw - self.centre(self.xi_sw)[0][0]
        mask = xi < self.xi_sw
        fill_profiles(mask, *self.centre(xi[mask]))

        return result

    def shock_radius(self, t):
        """The shock radius R = zeta0 t^delta at time t."""
        return self.zeta0 * t ** self.delta

    def front_radius(self, t):
        """The heat-front radius xi_f R at time t."""
        return self.xi_f * self.shock_radius(t)

    def time_at_front_radius(self, front_radius):
        """The time at which the heat front is at front_radius, from front_radius = xi_f zeta0 t^delta."""
        return (front_radius / (self.xi_f * self.zeta0)) ** (1. / self.delta)

    def solve(self, r, t):
        """Physical profiles at the radii r and the time t, for the root set in the attributes.

        From the similarity profiles at xi = r / R, R = zeta0 t^delta the shock radius:
            rho = rho0 r^(-omega) G,
            u = delta (r / t) U,
            p / rho = (delta r / t)^2 Theta,
            T = (rho^mu (p / rho) / Gamma)^(1 / beta),
            S = p delta (r / t) W.
        At r = 0, where G = 0 and Theta = inf, rho and p / rho are the limits rho0 R^(-omega) G0 and
        (delta R / t)^2 Theta0 of the centre series.

        Arguments:
            r: 1d array-like of radii r >= 0, in any order.
            t: time, > 0.

        Returns:
            dict with density, velocity, pressure, temperature, internal_energy (specific, e = p / ((gamma - 1) rho)),
            radiation_energy_density (a T^4), radiation_pressure (a T^4 / 3) and radiation_flux (S), each a 1d
            array of the length of r.

        Raises:
            ValueError: if t <= 0, r is not 1d, finite and >= 0, or the solver is not set up (setup_solver), or
            the root attributes are not a root.
        """
        if not t > 0.:
            raise ValueError(f"t must be positive, got {t}")
        self.assert_root_set()

        r = np.array(r, dtype=float)
        R = self.shock_radius(t)
        profiles = self.calculate_self_similar_profiles(r / R)

        density = np.empty_like(r)
        p_over_rho = np.empty_like(r)
        centre = r == 0.
        off_centre = np.logical_not(centre)
        density[off_centre] = self.rho0 * r[off_centre] ** (-self.omega) * profiles['G'][off_centre]
        p_over_rho[off_centre] = (self.delta * r[off_centre] / t) ** 2 * profiles['Theta'][off_centre]
        density[centre] = self.rho0 * R ** (-self.omega) * self.centre_coefficients['G0']
        p_over_rho[centre] = (self.delta * R / t) ** 2 * self.centre_coefficients['Theta0']

        pressure = density * p_over_rho
        temperature = (density ** self.mu * p_over_rho / self.Gamma) ** (1. / self.beta)
        radiation_energy_density = self.a * temperature ** 4

        return {
            'density': density,
            'velocity': self.delta * r / t * profiles['U'],
            'pressure': pressure,
            'temperature': temperature,
            'internal_energy': p_over_rho / (self.gamma - 1.),
            'radiation_energy_density': radiation_energy_density,
            'radiation_pressure': radiation_energy_density / 3.,
            'radiation_flux': pressure * self.delta * r / t * profiles['W'],
        }
