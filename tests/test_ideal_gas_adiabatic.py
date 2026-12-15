import unittest

import numpy as np

from generalized_sedov_solver import GeneralizedSedovSolver, IdealGasAdiabaticSolver


# Case 7 of the paper, as in examples.ADIABATIC_CASES
CASE_7 = dict(geometry="spherical", gamma=1.25, cal_F=45868385265.09254, rho0=3.876917401302671e+22, E=1e51)
AU = 1.495978707e13
HOUR = 3600.


class IdealGasAdiabaticTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.solver = IdealGasAdiabaticSolver(**CASE_7).setup_solver(ln_Pi_grid=[13., 15.])
        cls.time = cls.solver.time_at_front_radius(AU)
        cls.radius = cls.solver.shock_radius(cls.time)

    def test_case_7_shock_and_energy(self):
        s = self.solver
        np.testing.assert_allclose([s.Pi, s.E_dimensionless, self.time / HOUR],
                                   [1.06637419e6, 5.66318116, 5.37023688], rtol=1e-8)
        profiles = s.calculate_self_similar_profiles([1., np.nextafter(1., 2.)])
        np.testing.assert_allclose(profiles["G"], [7.98413116, 1.])
        np.testing.assert_allclose(profiles["P"] / 3., [1.03224945, 0.])

    def test_logarithmic_centre(self):
        s = self.solver
        cutoff = np.exp(s.solution.t[-1])
        xi = np.array([0., 1e-250, cutoff / 100., cutoff * (1. - 1e-10), cutoff, cutoff * (1. + 1e-10)])
        profiles = s.calculate_self_similar_profiles(xi)
        self.assertEqual(profiles["U"][0], 0.75)
        self.assertEqual(profiles["G"][0], 0.)
        self.assertTrue(np.isposinf(profiles["Theta"][0]))
        self.assertTrue(np.isposinf(profiles["P"][0]))
        np.testing.assert_allclose(profiles["P"][2] - profiles["P"][4],
                                   3 * s.n * (s.nu0 - 6) / 8 * np.log(100.))
        physical = s.solve(xi * self.radius, self.time)
        for key, values in physical.items():
            with self.subTest(field=key):
                self.assertTrue(np.all(np.isfinite(values)))
                np.testing.assert_allclose(values[-3:], values[-2], rtol=1e-8)
        for key in ("density", "velocity", "pressure"):
            self.assertEqual(physical[key][0], 0.)
        self.assertGreater(physical["temperature"][0], 0.)
        np.testing.assert_allclose(physical["internal_energy"], s.cal_F * physical["temperature"])
        total_pressure = physical["pressure"] + physical["radiation_pressure"]
        np.testing.assert_allclose(total_pressure[:3], total_pressure[4], rtol=1e-10)

    def test_ambient_only(self):
        r = self.radius * np.array([1.1, 2.])
        profiles = self.solver.solve(r, self.time)
        np.testing.assert_allclose(profiles["density"], self.solver.rho0 * r ** (-self.solver.omega))
        for key in ("pressure", "temperature", "velocity", "radiation_flux"):
            np.testing.assert_array_equal(profiles[key], np.zeros_like(r))

    def test_central_branch_constraints(self):
        for gamma in (1., 4. / 3., 5. / 3.):
            with self.subTest(gamma=gamma), self.assertRaises(ValueError):
                IdealGasAdiabaticSolver(**{**CASE_7, "gamma": gamma})
        with self.assertRaises(ValueError):
            GeneralizedSedovSolver(beta=1., mu=0., **CASE_7)
