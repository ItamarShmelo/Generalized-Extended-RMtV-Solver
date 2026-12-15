"""The explosions of examples.py without radiation, the references of its figures.

* The explosions of CASES: GeneralizedRMtVSolver with the radiation constant a multiplied by
  NO_RADIATION_FACTOR and cal_G divided by it (no_radiation_parameters). The conductivity coefficient
  chi0 = 4 a c cal_G / 3 is unchanged, while Pi = C1 rho0^(-q2) zeta0^(2 q1 / delta), proportional to a at a
  given zeta0, becomes negligible: the limit Pi -> 0, RMtV's heat front and isothermal shock in a gas
  without radiation energy and pressure. For mu = 0 the material maps onto that of the original RMtV solver,
  rmtv_solver.RMtVSolver (the package rmtv-solver), and rmtv_reference solves the same explosion with it.
* The explosion of ADIABATIC_CASES (Case 7): the Sedov solution of sedovpy (Kamm & Timmes) for the same gamma,
  omega, rho0 and E, SedovWithoutRadiation.
"""
import logging

# before numpy and scipy, see _generalized_rmtv_utils
from generalized_rmtv_solver import GEOMETRIES, GeneralizedRMtVSolver, Units

import numpy as np

logger = logging.getLogger(__name__)

# a -> a NO_RADIATION_FACTOR and cal_G -> cal_G / NO_RADIATION_FACTOR give Pi ~ 1e-10 - 1e-7 in the examples
NO_RADIATION_FACTOR = 1e-12

GEOMETRY_NAMES = {1: 'planar', 2: 'cylindrical', 3: 'spherical'}

# sedovpy's profiles are valid for r >= SEDOVPY_VALID_FACTOR r[imin] (SedovWithoutRadiation)
SEDOVPY_VALID_FACTOR = 3.

# the canonical RMtV explosions, those of canonical_case in the examples.py of rmtv-solver (not installed with it):
# chi = chi0 rho^-2 T^6.5, gamma = 5/4, Gamma = 1e13 / eV and chi0 = 1e21 / (eV keV^6.5), in cgs with T in K
EV_TO_KELVIN = 11604.5250061657
RMTV_CANONICAL_PARAMETERS = {
    'gamma': 1.25,
    'rho0': 1.,
    'a': -2.,
    'b': 6.5,
    'chi0': 1e21 / EV_TO_KELVIN / (1e3 * EV_TO_KELVIN) ** 6.5,
    'Gamma': 1e13 / EV_TO_KELVIN,
}
RMTV_CANONICAL_Q = {'planar': 50e16, 'cylindrical': 200e16, 'spherical': 234.206e16}

# grids of setup_solver for the canonical RMtV explosions of rmtv_canonical_solver: xi_f = 1.598, 3.272, 2.000;
# ln b0 = 18.15, 18.59, 18.26
RMTV_CANONICAL_XI_F_GRIDS = {'planar': (1.55, 1.65), 'cylindrical': (3.2, 3.35), 'spherical': (1.95, 2.05)}
RMTV_CANONICAL_LN_B0 = {'planar': 18.15, 'cylindrical': 18.59, 'spherical': 18.26}


def no_radiation_parameters(parameters):
    """The arguments of GeneralizedRMtVSolver for the explosion of parameters without radiation: a times
    NO_RADIATION_FACTOR and cal_G divided by it, with the same conductivity chi0 = 4 a c cal_G / 3."""
    return dict(parameters, a=parameters['a'] * NO_RADIATION_FACTOR,
                cal_G=parameters['cal_G'] / NO_RADIATION_FACTOR)


def rmtv_canonical_solver(geometry):
    """The canonical RMtV explosion of geometry (RMTV_CANONICAL_PARAMETERS, RMTV_CANONICAL_Q) as a
    GeneralizedRMtVSolver without radiation, without its root, and the ln b0 grid of its setup_solver.

    The inverse mapping of rmtv_reference: mu = 0, lam = -1 - a = 1, and beta from q3 = b = 6.5 with alpha of
    the self-similarity, beta = (12 - 4 / n) / 9; cal_F = Gamma / (gamma - 1) and chi0 = beta chi0_rmtv.
    The spherical one is the Tri-Lab RMtV problem, with xi_f = 2 (heat front at twice the shock radius).
    """
    rmtv = RMTV_CANONICAL_PARAMETERS
    beta = (12. - 4. / GEOMETRIES[geometry]) / 9.
    radiation_constant = Units.arad * NO_RADIATION_FACTOR
    solver = GeneralizedRMtVSolver(geometry=geometry, gamma=rmtv['gamma'],
                                   cal_F=rmtv['Gamma'] / (rmtv['gamma'] - 1.), beta=beta, mu=0.,
                                   lam=-1. - rmtv['a'],
                                   cal_G=3. * beta * rmtv['chi0'] / (4. * radiation_constant * Units.clight),
                                   rho0=rmtv['rho0'], E=RMTV_CANONICAL_Q[geometry], a=radiation_constant,
                                   c=Units.clight)
    if not np.isclose(solver.q3, rmtv['b']):
        raise ValueError(f"q3 = {solver.q3} is not rmtv's b = {rmtv['b']}")
    ln_b0 = RMTV_CANONICAL_LN_B0[geometry]
    return solver, np.linspace(ln_b0 - 0.5, ln_b0 + 0.5, 21)


def rmtv_reference(solver):
    """Build the optional original RMtV reference for an explosion with mu = 0 and negligible radiation.

    With e = cal_F T^beta, rmtv's temperature is T_r = T^beta, with (gamma - 1) e = Gamma T_r. The flux
    S = -chi0 T^(3 + alpha) rho^-(1 + lambda) dT/dr is then
    S = -(chi0 / beta) T_r^q3 rho^q4 dT_r/dr: rmtv's exponents b = q3, a = q4 = -(1 + lambda) and
    constant chi0 / beta. rmtv's beta0 is b0 / beta.
    """

    from rmtv_solver import RMtVSolver

    if solver.mu != 0.:
        raise ValueError(f"rmtv has e proportional to its temperature: mu must be 0, got {solver.mu}")
    beta = solver.beta

    class RMtVReference(RMtVSolver):
        def solve(self, r, t):
            """Return T = T_r^(1 / beta) under 'temperature'; NaN below xi_sw of the shock radius."""
            profiles = super().solve(r, t)
            profiles['temperature'] = profiles['temperature'] ** (1. / beta)
            return profiles

    return RMtVReference(gamma=solver.gamma, rho0=solver.rho0, n=solver.n, a=solver.q4, b=solver.q3,
                         chi0=solver.chi0 / beta, Q=solver.E, Gamma=solver.Gamma)


class SedovWithoutRadiation:
    """The Sedov solution of sedovpy for the explosion of a GeneralizedSedovSolver without radiation:
    the same gamma, omega, rho0 and E, with T from e = cal_F T^beta rho^-mu.

    sedovpy loses precision near the centre: it stops below the radius r[imin] at which its solution stops
    changing (about 1e-2 of the shock radius in Case 7), and is noisy just above it. The profiles
    are NaN for r < SEDOVPY_VALID_FACTOR r[imin].
    """

    def __init__(self, solver):
        from sedov import Sedov

        self.solver = solver
        self.delta = solver.delta
        self.sedov = Sedov(geometry=GEOMETRY_NAMES[solver.n], gamma=solver.gamma, rho0=solver.rho0,
                           omega=solver.omega, eblast=solver.E)

    def shock_radius(self, t):
        return self.sedov.get_shock_position(t)

    def solve(self, r, t):
        """Physical profiles at the radii r (increasing) and the time t: density, velocity, pressure,
        internal_energy and temperature."""
        s = self.solver
        result = self.sedov.solve(np.asarray(r, dtype=float), t)
        profiles = {
            'density': result['density'],
            'velocity': result['velocity'],
            'pressure': result['pressure'],
            'internal_energy': result['energy'],
        }
        profiles = {key: value.copy() for key, value in profiles.items()}
        invalid = np.asarray(r) < SEDOVPY_VALID_FACTOR * r[result['imin']]
        for value in profiles.values():
            value[invalid] = np.nan
        profiles['temperature'] = (profiles['internal_energy'] * profiles['density'] ** s.mu / s.cal_F) ** (1. / s.beta)
        return profiles

    def calculate_self_similar_profiles(self, xi):
        """The similarity variables U = u / (delta r / t), G = rho / (rho0 r^(-omega)) and
        Theta = (p / rho) / (delta r / t)^2 at xi = r / R (increasing, 0 < xi <= 1), R the shock radius."""
        t = 1.
        r = np.asarray(xi, dtype=float) * self.shock_radius(t)
        profiles = self.solve(r, t)
        scale = self.delta * r / t
        return {
            'U': profiles['velocity'] / scale,
            'G': profiles['density'] * r ** self.solver.omega / self.solver.rho0,
            'Theta': profiles['pressure'] / profiles['density'] / scale ** 2,
        }
