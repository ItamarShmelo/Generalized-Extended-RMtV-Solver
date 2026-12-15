"""The seven cases of the paper: self-similar point explosions with equilibrium radiation diffusion.

CASES lists Cases 1-6, the explosions with radiation diffusion: an ideal gas (beta = 1, mu = 0, lam = 0) in
planar, cylindrical and spherical geometry (case_1, case_2, case_3), and a gas with a power-law equation of state
(beta = 1.6, mu = 0.15, lam = 0.2) in the same three geometries (case_4, case_5, case_6). ADIABATIC_CASES lists
Case 7 (case_7), the explosion of case_3 without diffusion: Sedov with radiation pressure in an ideal gas, solved by
IdealGasAdiabaticSolver. All have gamma = 5/4. The units are cgs with T in K: the radiation constant a and the
speed of light c of Units. The released energy is E = 1e51 erg / (2 au)^(3 - n) (erg/cm^2 planar, erg/cm
cylindrical, erg spherical), and the shock reaches 1 au at a few hours. Each case has its stored root;
calculate_root_of_case and calculate_root_of_adiabatic_case recalculate it.
The figures of the profiles also show the explosions without radiation of no_radiation.py. With the optional
packages rmtv-solver and sedovpy installed, compare_no_radiation_with_rmtv checks those of Cases 1-3 (mu = 0)
against rmtv-solver, and plot_adiabatic_profiles(compare_without_radiation=True) adds the Sedov solution of sedovpy.
"""
import logging
from pathlib import Path

# before numpy and scipy, see _generalized_rmtv_utils
from generalized_rmtv_solver import (TRIAL_LOWER, TRIAL_PRECURSOR_SONIC, TRIAL_UPPER,
                                     GeneralizedRMtVSolver, Units)

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from matplotlib.lines import Line2D

from no_radiation import (GEOMETRY_NAMES, RMTV_CANONICAL_XI_F_GRIDS, SedovWithoutRadiation,
                          no_radiation_parameters, rmtv_canonical_solver, rmtv_reference)
from generalized_sedov_solver import IdealGasAdiabaticSolver

logger = logging.getLogger(__name__)

FIGURES = Path(__file__).resolve().parent / 'figures'

ROOT_ATTRIBUTES = ('xi_f', 'b0', 'zeta0', 'Pi', 'xi_sw')

# the astronomical unit [cm] and the hour [s], the units of length and time of the figures
AU = 1.495978707e13
HOUR = 3600.

# the released energy [erg]; for n = 1 and 2 it is divided by (2 au)^(3 - n)
E_SPHERICAL = 1e51
BOX = 2. * AU

# the curves of the explosions without radiation in the figures
NO_RADIATION_STYLE = {'color': '0.45', 'ls': '--', 'lw': 1.2}

# Each case has its label, the arguments of GeneralizedRMtVSolver, the grids of setup_solver (narrow around the
# root) and the root attributes found by calculate_root_of_case; under 'no_radiation' the same for the explosion
# without radiation (no_radiation.py), found by calculate_no_radiation_root_of_case.
CASES = {
    'case_1': {
        'label': 'Case 1: ideal gas, planar',
        'parameters': {
            'geometry': 'planar',
            'gamma': 1.25,
            'cal_F': 70083988915.09187,
            'beta': 1.,
            'mu': 0.,
            'cal_G': 17791743.755981576,
            'lam': 0.,
            'rho0': 943.5527703550598,
            'E': E_SPHERICAL / BOX ** 2,
            'a': Units.arad,
            'c': Units.clight,
        },
        'xi_f_grid': (1.24, 1.29),
        'ln_b0_grid': np.linspace(7.8, 9., 31),
        'stored_root': {
            'xi_f': 1.2625378666571327,
            'b0': 4104.057523213092,
            'zeta0': 1744886940.78716,
            'Pi': 20501.17581449438,
            'xi_sw': 0.0018903668423094614,
        },
        'no_radiation': {
            'xi_f_grid': (1.5, 2.),
            'ln_b0_grid': np.linspace(7.5, 9., 31),
            'stored_root': {
                'xi_f': 1.6616233597046906,
                'b0': 3657.45667149584,
                'zeta0': 1700781683.9106638,
                'Pi': 1.7247549339751518e-08,
                'xi_sw': 1.002690409748716e-07,
            },
        },
    },
    'case_2': {
        'label': 'Case 2: ideal gas, cylindrical',
        'parameters': {
            'geometry': 'cylindrical',
            'gamma': 1.25,
            'cal_F': 42984574556.00328,
            'beta': 1.,
            'mu': 0.,
            'cal_G': 9.85873030731306e-06,
            'lam': 0.,
            'rho0': 3822991402604.488,
            'E': E_SPHERICAL / BOX,
            'a': Units.arad,
            'c': Units.clight,
        },
        'xi_f_grid': (1.37, 1.43),
        'ln_b0_grid': np.linspace(16.2, 17.8, 33),
        'stored_root': {
            'xi_f': 1.4019962720049153,
            'b0': 24009114.103041876,
            'zeta0': 4695578401.361014,
            'Pi': 511805.98560874106,
            'xi_sw': 0.006712013937473814,
        },
        'no_radiation': {
            'xi_f_grid': (20., 40.),
            'ln_b0_grid': np.linspace(13.8, 15., 31),
            'stored_root': {
                'xi_f': 21.776430228550154,
                'b0': 1772407.9730953865,
                'zeta0': 3618327327.6780777,
                'Pi': 7.248464733636785e-08,
                'xi_sw': 0.00012818685825446226,
            },
        },
    },
    'case_3': {
        'label': 'Case 3: ideal gas, spherical',
        'parameters': {
            'geometry': 'spherical',
            'gamma': 1.25,
            'cal_F': 45868385265.09254,
            'beta': 1.,
            'mu': 0.,
            'cal_G': 2.056038276809796e-09,
            'lam': 0.,
            'rho0': 3.876917401302671e+22,
            'E': E_SPHERICAL,
            'a': Units.arad,
            'c': Units.clight,
        },
        'xi_f_grid': (1.52, 1.6),
        'ln_b0_grid': np.linspace(17.8, 19.6, 37),
        'stored_root': {
            'xi_f': 1.5777410770738074,
            'b0': 153825335.0426656,
            'zeta0': 10477770846.66883,
            'Pi': 524528.4240618518,
            'xi_sw': 0.014333354677343872,
        },
        'no_radiation': {
            'xi_f_grid': (10., 20.),
            'ln_b0_grid': np.linspace(15.2, 16.5, 33),
            'stored_root': {
                'xi_f': 15.6383626774105,
                'b0': 8417006.886855595,
                'zeta0': 8354901784.857532,
                'Pi': 8.10152477231028e-08,
                'xi_sw': 0.004001034616244983,
            },
        },
    },
    'case_4': {
        'label': 'Case 4: power-law gas, planar',
        'parameters': {
            'geometry': 'planar',
            'gamma': 1.25,
            'cal_F': 2318912.9564720937,
            'beta': 1.6,
            'mu': 0.15,
            'cal_G': 1511.433769297404,
            'lam': 0.2,
            'rho0': 254.0539514619212,
            'E': E_SPHERICAL / BOX ** 2,
            'a': Units.arad,
            'c': Units.clight,
        },
        'xi_f_grid': (1.23, 1.28),
        'ln_b0_grid': np.linspace(4.6, 5.6, 31),
        'stored_root': {
            'xi_f': 1.260723780600819,
            'b0': 159.77387160097618,
            'zeta0': 2112301844.4513807,
            'Pi': 113.72135627685805,
            'xi_sw': 0.005552101660473268,
        },
        'no_radiation': {
            'xi_f_grid': (1.3, 1.5),
            'ln_b0_grid': np.linspace(4.2, 5.6, 29),
            'stored_root': {
                'xi_f': 1.4373510869581645,
                'b0': 152.95577631415264,
                'zeta0': 2071938751.666985,
                'Pi': 1.0641630833275304e-10,
                'xi_sw': 6.773375213825471e-07,
            },
        },
    },
    'case_5': {
        'label': 'Case 5: power-law gas, cylindrical',
        'parameters': {
            'geometry': 'cylindrical',
            'gamma': 1.25,
            'cal_F': 2018098.6712479575,
            'beta': 1.6,
            'mu': 0.15,
            'cal_G': 1.3343624524602466e-09,
            'lam': 0.2,
            'rho0': 274835277694.37555,
            'E': E_SPHERICAL / BOX,
            'a': Units.arad,
            'c': Units.clight,
        },
        'xi_f_grid': (1.38, 1.45),
        'ln_b0_grid': np.linspace(8.6, 10.2, 33),
        'stored_root': {
            'xi_f': 1.4267446590106923,
            'b0': 11513.332295732773,
            'zeta0': 6349766784.777205,
            'Pi': 338.83650389283497,
            'xi_sw': 0.0012783387775852112,
        },
        'no_radiation': {
            'xi_f_grid': (3., 5.),
            'ln_b0_grid': np.linspace(8.2, 9.8, 33),
            'stored_root': {
                'xi_f': 3.0254992452875333,
                'b0': 7141.049408447479,
                'zeta0': 5846589314.469854,
                'Pi': 2.4591651989406884e-10,
                'xi_sw': 0.0029595610338363234,
            },
        },
    },
    'case_6': {
        'label': 'Case 6: power-law gas, spherical',
        'parameters': {
            'geometry': 'spherical',
            'gamma': 1.25,
            'cal_F': 1590818.9765121895,
            'beta': 1.6,
            'mu': 0.15,
            'cal_G': 1.8232664113571324e-13,
            'lam': 0.2,
            'rho0': 7.253952215342291e+20,
            'E': E_SPHERICAL,
            'a': Units.arad,
            'c': Units.clight,
        },
        'xi_f_grid': (1.6, 1.7),
        'ln_b0_grid': np.linspace(10.3, 12.2, 39),
        'stored_root': {
            'xi_f': 1.6194074257766684,
            'b0': 72349.7380061457,
            'zeta0': 15110913224.777163,
            'Pi': 712.11920300408,
            'xi_sw': 0.008075282903659088,
        },
        'no_radiation': {
            'xi_f_grid': (5., 5.5),
            'ln_b0_grid': np.linspace(9., 11., 41),
            'stored_root': {
                'xi_f': 5.416459589647485,
                'b0': 21664.772855177616,
                'zeta0': 12905674134.057873,
                'Pi': 3.600374071809627e-10,
                'xi_sw': 0.005977154144141402,
            },
        },
    },
}


# Case 7, the explosion of case_3 without diffusion (cal_G = 0): Sedov with radiation pressure in an ideal gas.
# Its label, the arguments of IdealGasAdiabaticSolver, the grid of ln Pi of setup_solver and the radiation number
# Pi found by calculate_root_of_adiabatic_case.
ADIABATIC_CASES = {
    'case_7': {
        'label': 'Case 7: ideal gas, spherical, adiabatic',
        'parameters': {
            'geometry': 'spherical',
            'gamma': 1.25,
            'cal_F': 45868385265.09254,
            'rho0': 3.876917401302671e+22,
            'E': E_SPHERICAL,
            'a': Units.arad,
            'c': Units.clight,
        },
        'ln_Pi_grid': np.linspace(13., 15., 3),
        'stored_root': {
            'Pi': 1066374.1912751396,
        },
    },
}


def case_solver(name):
    """The solver of the case name of CASES, without its root."""
    return GeneralizedRMtVSolver(**CASES[name]['parameters'])


def calculate_root_of_case(name):
    """Calculate the root of the case name (a minute or two), compare it with the stored root and return the
    solver."""
    case = CASES[name]
    solver = case_solver(name).setup_solver(xi_f_grid=case['xi_f_grid'], ln_b0_grid=case['ln_b0_grid'])
    for attribute, stored in case['stored_root'].items():
        value = getattr(solver, attribute)
        logger.info(f"{attribute:6s} = {value:.15g}, stored {stored:.15g}, relative difference {value / stored - 1.:.2e}")
    return solver


def case_solver_with_stored_root(name):
    """The solver of the case name, with its stored root."""
    solver = case_solver(name)
    for attribute, value in CASES[name]['stored_root'].items():
        setattr(solver, attribute, value)
    return solver


def no_radiation_case_solver(name):
    """The solver of the case name of CASES without radiation (no_radiation_parameters), without its root."""
    return GeneralizedRMtVSolver(**no_radiation_parameters(CASES[name]['parameters']))


def calculate_no_radiation_root_of_case(name):
    """Calculate the root of the case name without radiation, compare it with the stored root and return the
    solver."""
    case = CASES[name]['no_radiation']
    solver = no_radiation_case_solver(name).setup_solver(xi_f_grid=case['xi_f_grid'], ln_b0_grid=case['ln_b0_grid'])
    for attribute, stored in case['stored_root'].items():
        value = getattr(solver, attribute)
        logger.info(f"{attribute:6s} = {value:.15g}, stored {stored:.15g}, relative difference {value / stored - 1.:.2e}")
    return solver


def no_radiation_case_solver_with_stored_root(name):
    """The solver of the case name without radiation, with its stored root."""
    solver = no_radiation_case_solver(name)
    for attribute, value in CASES[name]['no_radiation']['stored_root'].items():
        setattr(solver, attribute, value)
    return solver


def compare_with_rmtv(solver, ln_beta0_grid, name='', front_radius=1.):
    """Compare the root and the profiles of solver, an explosion without radiation with mu = 0 and its root set,
    with those of the optional rmtv-solver reference and return the relative differences.

    rmtv's beta0 is searched on ln_beta0_grid, and its xi_f with xi_f - 1 within 5 % of that of solver. The
    differences are those of beta0 = b0 / beta at the xi_f of solver, and of xi_f, beta0 and zeta0 = zeta at
    the root of rmtv, and the L1 differences of the density, velocity, pressure and temperature (relative to the
    L1 norm of solver's profile) on r in (max(0.01, xi_sw of rmtv) R, 1.05 front_radius), at the time the heat
    front of solver is at front_radius, without the zones within 0.002 front_radius of the shock and of the
    heat front of either solver. Below xi_sw R rmtv's profiles are NaN.
    """
    reference = rmtv_reference(solver)
    beta0_at_xi_f = reference.find_beta0(solver.xi_f, ln_beta0_grid)[0]['beta0']
    reference.setup_solver(xi_f_grid=1. + (solver.xi_f - 1.) * np.array([0.95, 1.05]), ln_beta0_grid=ln_beta0_grid)

    t = solver.time_at_front_radius(front_radius)
    r = np.linspace(0., 1.05 * front_radius, 4201)
    ours, theirs = solver.solve(r, t), reference.solve(r, t)
    near = 0.002 * front_radius
    jumps = (solver.shock_radius(t), solver.front_radius(t), reference.shock_radius(t),
             reference.heat_front_radius(t))
    mask = ((r > max(0.01, reference.xi_sw) * solver.shock_radius(t))
            & np.all([np.abs(r - jump) > near for jump in jumps], axis=0))
    differences = {
        'beta0(xi_f)': beta0_at_xi_f * solver.beta / solver.b0 - 1.,
        'xi_f': reference.xi_f / solver.xi_f - 1.,
        'beta0': reference.beta0 * solver.beta / solver.b0 - 1.,
        'zeta0': reference.zeta / solver.zeta0 - 1.,
    }
    for key in ('density', 'velocity', 'pressure', 'temperature'):
        ours_key = ours[key][mask]
        differences[key] = np.sum(np.abs(theirs[key][mask] - ours_key)) / np.sum(np.abs(ours_key))
    logger.info(f"{name} against rmtv-solver: xi_f = {reference.xi_f:.10g} (ours {solver.xi_f:.10g}), "
                f"beta0 = {reference.beta0:.10g} (ours b0 / beta = {solver.b0 / solver.beta:.10g}); relative "
                "differences " + ', '.join(f"{key} {value:.2e}" for key, value in differences.items()))
    return differences


def compare_no_radiation_with_rmtv():
    """Compare the explosions without radiation with mu = 0 (case_1, case_2 and case_3, with the heat front at
    1 au) and the canonical RMtV explosions of rmtv-solver (rmtv_canonical_solver, with the heat front at 1 cm)
    with rmtv-solver, and return the relative differences of compare_with_rmtv by name. A few minutes."""
    differences = {}
    for name, case in CASES.items():
        if case['parameters']['mu'] == 0.:
            solver = no_radiation_case_solver_with_stored_root(name)
            ln_beta0 = np.log(solver.b0 / solver.beta)
            differences[name] = compare_with_rmtv(solver, ln_beta0 + np.linspace(-0.3, 0.3, 13), name,
                                                  front_radius=AU)
    for geometry in GEOMETRY_NAMES.values():
        solver, ln_b0_grid = rmtv_canonical_solver(geometry)
        solver.setup_solver(xi_f_grid=RMTV_CANONICAL_XI_F_GRIDS[geometry], ln_b0_grid=ln_b0_grid)
        name = f'canonical {geometry} RMtV'
        differences[name] = compare_with_rmtv(solver, ln_b0_grid - np.log(solver.beta), name)
    return differences


def adiabatic_case_solver(name):
    """The solver of the case name of ADIABATIC_CASES, without its root."""
    return IdealGasAdiabaticSolver(**ADIABATIC_CASES[name]['parameters'])


def calculate_root_of_adiabatic_case(name):
    """Calculate Pi of the case name of ADIABATIC_CASES (a few seconds), compare it with the stored one and return
    the solver."""
    case = ADIABATIC_CASES[name]
    solver = adiabatic_case_solver(name).setup_solver(ln_Pi_grid=case['ln_Pi_grid'])
    stored = case['stored_root']['Pi']
    logger.info(f"Pi     = {solver.Pi:.15g}, stored {stored:.15g}, relative difference {solver.Pi / stored - 1.:.2e}")
    return solver


def adiabatic_case_solver_with_stored_root(name):
    """The solver of the case name of ADIABATIC_CASES, with its stored Pi (one integration of the shocked gas)."""
    solver = adiabatic_case_solver(name)
    solver.set_root(ADIABATIC_CASES[name]['stored_root']['Pi'])
    return solver


def any_case_solver_with_stored_root(name):
    """The solver of the case name of CASES or ADIABATIC_CASES, with its stored root."""
    if name in ADIABATIC_CASES:
        return adiabatic_case_solver_with_stored_root(name)
    return case_solver_with_stored_root(name)


def time_at_shock_radius(solver, radius):
    """The time at which the shock of solver, with its root set, is at radius: R = zeta0 t^delta."""
    return (np.asarray(radius) / solver.zeta0) ** (1. / solver.delta)


def show_or_save(fig, filename):
    """Show fig, or save it to filename and close it."""
    if filename is None:
        plt.show()
        return
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    logger.info(f"saved {filename}")


def plot_sonic_lines(ax, solver):
    """The sonic lines U = 1 -+ sqrt((1 - mu) Theta), U = 1 and U0 in the (sqrt(Theta), U) plane."""
    s = np.linspace(0., 2., 50)
    for sign, label in ((-1., 'sonic lines'), (1., None)):
        ax.plot(s, 1. + sign * np.sqrt(1. - solver.mu) * s, color='0.5', lw=0.8, label=label)
    ax.axhline(1., color='0.5', ls='--', lw=0.8, label='$U=1$')
    ax.axhline(solver.U0, color='C2', ls='-.', lw=1.2, label=r'$U_0=\omega/n$')


def add_no_radiation_legend(fig, heat_front=True):
    """The legend of the curves with and without radiation and of the shocks and heat fronts, above the axes."""
    handles = [Line2D([], [], color='k', lw=1.2, label='with radiation'),
               Line2D([], [], **NO_RADIATION_STYLE, label='without radiation'),
               Line2D([], [], color='C3', ls=':', lw=1.2, label='shock')]
    if heat_front:
        handles.append(Line2D([], [], color='C0', ls=':', lw=1.2, label='heat front'))
    handles.append(Line2D([], [], color=NO_RADIATION_STYLE['color'], ls=':', lw=1.2,
                          label='shock' + (', heat front' if heat_front else '') + ' without radiation'))
    fig.legend(handles=handles, loc='outside lower center', ncols=len(handles), frameon=False)


def plot_self_similar_profiles_and_integration_path(name='case_3', solver=None, no_radiation_solver=None,
                                                    filename=None):
    """Profiles U, G, Theta, W and P of the case name, and its integration path in the (sqrt(Theta), U) plane,
    with the profiles U, G, Theta and W of the explosion without radiation (each against xi = r / R with its own
    shock radius R).

    solver and no_radiation_solver are those of the case with and without radiation with their roots
    calculated, as returned by calculate_root_of_case and calculate_no_radiation_root_of_case; if None, the
    stored roots are used. The figure is saved to filename if given, else shown.
    """
    if solver is None:
        solver = case_solver_with_stored_root(name)
    if no_radiation_solver is None:
        no_radiation_solver = no_radiation_case_solver_with_stored_root(name)

    xi = np.concatenate([np.geomspace(1e-4, 1., 400),
                         np.geomspace(1., 1.12 * max(solver.xi_f, no_radiation_solver.xi_f), 600)])
    no_radiation = no_radiation_solver.calculate_self_similar_profiles(xi)
    profiles = solver.calculate_self_similar_profiles(xi)
    logger.info('shock: ' + ', '.join(f"{key} = {value:.6g}" for key, value in solver.shock.items()))
    logger.info(f"G1 / G2 = {solver.shock['G1'] / solver.shock['G2']:.10g}")
    logger.info('centre: ' + ', '.join(f"{key} = {value:.6g}" for key, value in solver.centre_coefficients.items()))
    logger.info(f"centre mismatch = {solver.centre_mismatch:.3g}")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    panels = (('U', '$U$', 'linear'), ('G', '$G$', 'linear'), ('Theta', r'$\Theta$', 'log'), ('W', '$W$', 'linear'),
              ('P', r'$\mathcal{P}=aT^4/p$', 'log'))
    for ax, (key, title, yscale) in zip(axes.flat, panels):
        ax.plot(xi, profiles[key], 'k-', lw=1.2)
        if key != 'P':
            ax.plot(xi, no_radiation[key], **NO_RADIATION_STYLE)
            ax.axvline(no_radiation_solver.xi_f, color=NO_RADIATION_STYLE['color'], ls=':', lw=0.8)
        ax.set(xscale='log', yscale=yscale, xlabel=r'$\xi=r/R$', title=title)
    axes[0, 0].axhline(solver.U0, color='C2', ls='-.', lw=1.2)
    for ax in axes.flat[:5]:
        ax.axvline(1., color='C3', ls=':', lw=0.8)
        ax.axvline(solver.xi_f, color='C0', ls=':', lw=0.8)
        ax.axvspan(xi[0], solver.xi_sw, color='0.9')

    ax = axes[1, 2]
    pre, shocked = xi >= 1., xi < 1.
    for mask, color, label in ((pre, 'C0', 'precursor'), (shocked, 'C3', 'shocked gas')):
        ax.plot(np.sqrt(profiles['Theta'][mask]), profiles['U'][mask], color=color, lw=1.2, label=label)
    plot_sonic_lines(ax, solver)
    ax.set(xlim=(0., 2.), ylim=(0., 1.25), xlabel=r'$\sqrt{\Theta}$', ylabel='$U$', title=r'$(\sqrt{\Theta}, U)$ plane')
    ax.legend(frameon=False, loc='lower right')
    add_no_radiation_legend(fig)
    fig.suptitle(rf"{name}: $\xi_f={solver.xi_f:.4g}$ with radiation, ${no_radiation_solver.xi_f:.4g}$ without")
    show_or_save(fig, filename)


def plot_trials_around_root(name='case_3', solver=None, ln_b0_offsets=np.geomspace(1e-1, 1e-10, 10),
                            precursor_sonic_ln_b0_offsets=(3., 5., 8.), filename=None):
    """Trials of the root finding of b0 at the xi_f of the case name: U(xi) in the shocked gas and in the
    precursor, and the trials in the (sqrt(Theta), U) plane.

    The lower and upper trials have ln b0 = ln b0_root -+ each of ln_b0_offsets. A lower trial reaches the
    lower sonic line (or U < 0), an upper one goes to U -> 1; the closer b0 is to the root, the further the
    trial follows the regular trajectory towards the centre. The trials with ln b0 = ln b0_root - each of
    precursor_sonic_ln_b0_offsets reach the sonic line in the precursor, before the shock.
    solver is that of the case with its root calculated, as returned by calculate_root_of_case; if None, the
    stored root is used. The figure is saved to filename if given, else shown.
    """
    if solver is None:
        solver = case_solver_with_stored_root(name)

    xi = np.concatenate([np.geomspace(1e-4, 1., 400), np.linspace(1., solver.xi_f, 200)])
    profiles = solver.calculate_self_similar_profiles(xi)

    xi_f, b0, xi_sw = solver.xi_f, solver.b0, solver.xi_sw
    trials = [(i, solver._integrate_and_classify(xi_f, np.log(b0) + sign * offset))
              for i, offset in enumerate(ln_b0_offsets) for sign in (-1., 1.)]
    precursor_sonic_trials = [solver._integrate_and_classify(xi_f, np.log(b0) - offset)
                              for offset in precursor_sonic_ln_b0_offsets]
    # a trial sets the root attributes to its own b0
    solver._set_root_attributes(xi_f, b0)
    solver.xi_sw = xi_sw

    fig, (ax_shocked, ax_precursor, ax_plane) = plt.subplots(1, 3, figsize=(17, 5), constrained_layout=True,
                                                            width_ratios=(1.3, 0.8, 1.))

    def plot_trial(ax, result, **style):
        """U(xi) of the solve_ivp result on ax, and its trajectory in the (sqrt(Theta), U) plane."""
        ln_xi = np.linspace(result.t[0], result.t[-1], 500)
        U, _, lnTheta = result.sol(ln_xi)
        ax.plot(np.exp(ln_xi), U, **style)
        ax_plane.plot(np.exp(0.5 * lnTheta), U, **style)

    colormaps = {
        TRIAL_LOWER: plt.cm.Oranges,
        TRIAL_UPPER: plt.cm.Purples,
    }
    for i, trial in trials:
        if trial['kind'] not in colormaps:
            logger.info(f"trial at ln b0 = {trial['ln_b0']:.15g} is {trial['kind']}, not plotted")
            continue
        # darker the closer to the root
        color = colormaps[trial['kind']](0.3 + 0.7 * i / max(1, len(ln_b0_offsets) - 1))
        plot_trial(ax_precursor, trial['precursor'], color=color, lw=0.9)
        plot_trial(ax_shocked, trial['shocked'], color=color, lw=0.9)

    for trial in precursor_sonic_trials:
        if trial['kind'] != TRIAL_PRECURSOR_SONIC or trial['precursor'] is None:
            logger.info(f"trial at ln b0 = {trial['ln_b0']:.15g} is {trial['kind']} without a precursor "
                        "that reaches the sonic line, not plotted")
            continue
        precursor = trial['precursor']
        plot_trial(ax_precursor, precursor, color='0.4', ls='--', lw=0.9)
        U, _, lnTheta = precursor.y[:, -1]
        ax_precursor.plot(np.exp(precursor.t[-1]), U, 'x', color='0.4')
        ax_plane.plot(np.exp(0.5 * lnTheta), U, 'x', color='0.4')

    shocked, pre = xi < 1., xi >= 1.
    ax_shocked.plot(xi[shocked], profiles['U'][shocked], 'k--', lw=1.2)
    ax_shocked.axhline(solver.U0, color='C2', ls='-.', lw=1.2)
    ax_shocked.axvspan(xi[0], solver.xi_sw, color='0.9')
    ax_shocked.set(xscale='log', xlim=(xi[0], 1.), ylim=(0., 1.), xlabel=r'$\xi=r/R$', ylabel='$U$',
                   title='shocked gas')

    ax_precursor.plot(xi[pre], profiles['U'][pre], color='C0', lw=1.2)
    ax_precursor.axvline(xi_f, color='C0', ls=':', lw=0.8)
    ax_precursor.set(xlim=(1., 1.02 * xi_f), ylim=(0., 1.), xlabel=r'$\xi=r/R$', title='precursor')

    ax_plane.plot(np.sqrt(profiles['Theta'][pre]), profiles['U'][pre], color='C0', lw=1.2, label='precursor')
    ax_plane.annotate('', xy=(np.sqrt(solver.shock['Theta1']), solver.shock['U1']),
                      xytext=(np.sqrt(solver.shock['Theta2']), solver.shock['U2']),
                      arrowprops={
                          'arrowstyle': '->',
                          'color': 'C3',
                      })
    ax_plane.plot(np.sqrt(profiles['Theta'][shocked]), profiles['U'][shocked], 'k--', lw=1.2,
                  label='regular trajectory')
    plot_sonic_lines(ax_plane, solver)
    ax_plane.plot([], [], color=colormaps[TRIAL_LOWER](0.8), label='lower trials')
    ax_plane.plot([], [], color=colormaps[TRIAL_UPPER](0.8), label='upper trials')
    ax_plane.plot([], [], color='0.4', ls='--', marker='x', label='precursor reaches the sonic line')
    ax_plane.set(xlim=(0., 2.), ylim=(0., 1.25), xlabel=r'$\sqrt{\Theta}$', ylabel='$U$',
                 title=r'$(\sqrt{\Theta}, U)$ plane')
    ax_plane.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.01, 1.))

    fig.suptitle(rf"{name}: trials at $\xi_f={xi_f:.6g}$ with "
                 rf"$\ln\mathfrak{{b}}_0=\ln\mathfrak{{b}}_0^{{\rm root}}\mp\Delta$, "
                 rf"$\Delta$ from $10^{{{np.log10(ln_b0_offsets[0]):.3g}}}$ (light) "
                 rf"to $10^{{{np.log10(ln_b0_offsets[-1]):.3g}}}$ (dark)")
    show_or_save(fig, filename)


# the panels of the physical profiles: title, y scale and the (key of solve, label, colour) of each curve
PHYSICAL_PANELS = (
    (r'density $\rho$ [g/cm$^3$]', 'log', (('density', None, 'k'),)),
    (r'velocity $u$ [cm/s]', 'linear', (('velocity', None, 'k'),)),
    (r'temperature $T$ [K]', 'log', (('temperature', None, 'k'),)),
    (r'pressure [erg/cm$^3$]', 'log', (('pressure', 'gas $p$', 'k'),
                                       ('radiation_pressure', 'radiation $aT^4/3$', 'C1'))),
    (r'specific internal energy $e$ [erg/g]', 'log', (('internal_energy', None, 'k'),)),
    (r'radiation flux $S$ [erg/(cm$^2$ s)]', 'linear', (('radiation_flux', None, 'k'),)),
)


def draw_physical_profiles(axes, solver, r, t, profiles):
    """Draw the profiles returned by solver.solve(r, t) (r in cm) on the 2 x 3 axes against r in au, with the shock
    and the heat front.

    Returns the drawn lines: a list of (key, line) of the profiles, and the lists of the shock and front lines.
    """
    profile_lines, shock_lines, front_lines = [], [], []
    for ax, (title, yscale, curves) in zip(axes.flat, PHYSICAL_PANELS):
        for key, label, color in curves:
            profile_lines.append((key, ax.plot(r / AU, profiles[key], color=color, lw=1.2, label=label)[0]))
        shock_lines.append(ax.axvline(solver.shock_radius(t) / AU, color='C3', ls=':', lw=1.2))
        front_lines.append(ax.axvline(solver.front_radius(t) / AU, color='C0', ls=':', lw=1.2))
        ax.set(yscale=yscale, xlabel='$r$ [au]', title=title)
        if len(curves) > 1:
            ax.legend(frameon=False)
    return profile_lines, shock_lines, front_lines


def draw_no_radiation_profiles(axes, solver, r, t, profiles):
    """Draw the profiles returned by solver.solve(r, t) of an explosion without radiation on the 2 x 3 axes of
    draw_physical_profiles, but for the radiation pressure, with its shock and its heat front if inside r."""
    for ax, (_, _, curves) in zip(axes.flat, PHYSICAL_PANELS):
        for key, _, _ in curves:
            if key != 'radiation_pressure':
                ax.plot(r / AU, profiles[key], **NO_RADIATION_STYLE)
        for radius in (solver.shock_radius(t), solver.front_radius(t)):
            if radius <= r[-1]:
                ax.axvline(radius / AU, color=NO_RADIATION_STYLE['color'], ls=':', lw=1.2)


def plot_physical_profiles(name='case_3', solver=None, no_radiation_solver=None, shock_radius=AU,
                           filename=None):
    """Physical profiles of the case name when the shock is at shock_radius [cm] (1 au, the end of the benchmarks
    of the paper), out to 1.1 times the heat-front radius, with those of the explosion without radiation at the
    same time. The dotted lines are the shock (red) and the heat front (blue), and those without radiation (grey).

    solver and no_radiation_solver are those of the case with and without radiation with their roots
    calculated, as returned by calculate_root_of_case and calculate_no_radiation_root_of_case; if None, the
    stored roots are used. The figure is saved to filename if given, else shown.
    """
    if solver is None:
        solver = case_solver_with_stored_root(name)
    if no_radiation_solver is None:
        no_radiation_solver = no_radiation_case_solver_with_stored_root(name)

    t = time_at_shock_radius(solver, shock_radius)
    r = np.linspace(0., 1.1 * solver.front_radius(t), 1000)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), constrained_layout=True)
    draw_physical_profiles(axes, solver, r, t, solver.solve(r, t))
    draw_no_radiation_profiles(axes, no_radiation_solver, r, t, no_radiation_solver.solve(r, t))
    add_no_radiation_legend(fig)
    fig.suptitle(f"{name} at t = {t / HOUR:.4g} h: shock at R = {shock_radius / AU:.4g} au, heat front at "
                 f"{solver.front_radius(t) / AU:.4g} au; without radiation at "
                 f"{no_radiation_solver.shock_radius(t) / AU:.4g} au and {no_radiation_solver.front_radius(t) / AU:.4g} au")
    show_or_save(fig, filename)


def y_limits(values, yscale):
    """Fixed y limits of a panel of the animation that hold all values; on a log scale at most 6 decades."""
    top = values.max()
    if yscale == 'log':
        bottom = max(values[values > 0.].min(), 1e-6 * top)
        return bottom / 2., 2. * top
    margin = 0.05 * (top - values.min())
    return values.min() - margin, top + margin


def animate_physical_profiles(name='case_3', solver=None, final_shock_radius=AU, n_frames=40, fps=8,
                              filename=None):
    """Video of the physical profiles of the case name on a fixed grid in r, from the time the shock is at
    0.1 final_shock_radius [cm] until it reaches final_shock_radius, in frames equally spaced in the shock
    radius. The y limits of each panel are fixed and hold all frames. Saved to filename, by default
    figures/<name>_physical_profiles.mp4.

    solver is that of the case with its root calculated, as returned by calculate_root_of_case; if None, the
    stored root is used.
    """
    if solver is None:
        solver = case_solver_with_stored_root(name)
    if filename is None:
        filename = FIGURES / f'{name}_physical_profiles.mp4'

    shock_radii = np.linspace(0.1, 1., n_frames) * final_shock_radius
    times = time_at_shock_radius(solver, shock_radii)
    r = np.linspace(0., 1.1 * solver.front_radius(times[-1]), 1000)
    frames = [solver.solve(r, t) for t in times]

    limits = [y_limits(np.concatenate([frame[key] for frame in frames for key, _, _ in curves]), yscale)
              for _, yscale, curves in PHYSICAL_PANELS]

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True, dpi=120)
    profile_lines, shock_lines, front_lines = draw_physical_profiles(axes, solver, r, times[0], frames[0])
    for ax, ylim in zip(axes.flat, limits):
        ax.set(xlim=(r[0] / AU, r[-1] / AU), ylim=ylim)
    title = fig.suptitle('')

    # the axes do not change, so the frames only move the lines; the layout of the first frame holds for
    # all of them, and recomputing it in every frame would take most of the time
    fig.canvas.draw()
    fig.set_layout_engine('none')

    def draw_frame(i):
        for key, line in profile_lines:
            line.set_ydata(frames[i][key])
        for line in shock_lines:
            line.set_xdata([shock_radii[i] / AU] * 2)
        for line in front_lines:
            line.set_xdata([solver.front_radius(times[i]) / AU] * 2)
        title.set_text(f"{name} at t = {times[i] / HOUR:.4g} h: shock at {shock_radii[i] / AU:.3g} au")

    FuncAnimation(fig, draw_frame, frames=n_frames).save(filename, writer=FFMpegWriter(fps=fps))
    plt.close(fig)
    logger.info(f"saved {filename}")


def plot_adiabatic_profiles(name='case_7', solver=None, shock_radius=AU, filename=None, *,
                            compare_without_radiation=False):
    """Similarity profiles (top) and physical profiles when the shock is at shock_radius [cm] (bottom) of the
    case name of ADIABATIC_CASES. With compare_without_radiation=True (needs the optional package sedovpy), with
    the Sedov solution without radiation (SedovWithoutRadiation): its similarity profiles against xi = r / R
    with its own shock radius R, its physical profiles at the same time, out to 1.1 times the larger shock radius.

    solver is that of the case with its root calculated, as returned by calculate_root_of_adiabatic_case; if
    None, the stored root is used. The figure is saved to filename if given, else shown.
    """
    if solver is None:
        solver = adiabatic_case_solver_with_stored_root(name)
    reference = SedovWithoutRadiation(solver) if compare_without_radiation else None

    xi = np.geomspace(1e-6, 1., 800)
    profiles = solver.calculate_self_similar_profiles(xi)
    reference_profiles = reference.calculate_self_similar_profiles(xi) if reference is not None else {}
    logger.info(f"{name}: Pi = {solver.Pi:.10g}, zeta0 = {solver.zeta0:.10g}, "
                f"E_dimensionless = {solver.E_dimensionless:.10g}, "
                + ', '.join(f"{key} = {value:.6g}" for key, value in solver.shock.items())
                + f", U(1e-6) = {profiles['U'][0]:.6f}")

    fig, axes = plt.subplots(2, 4, figsize=(17, 7.5), constrained_layout=True)
    panels = (('U', '$U$', 'linear'), ('G', '$G$', 'log'), ('Theta', r'$\Theta$', 'log'),
              ('P', r'$\mathcal{P}=aT^4/p$', 'log'))
    for ax, (key, title, yscale) in zip(axes[0], panels):
        values = profiles[key]
        ax.plot(xi, values, 'k-', lw=1.2)
        if key in reference_profiles:
            ax.plot(xi, reference_profiles[key], **NO_RADIATION_STYLE)
        ax.set(xscale='log', yscale=yscale, xlabel=r'$\xi=r/R$', title=title)
    axes[0, 0].axhline(solver.U0, color='C2', ls='-.', lw=1.2, label='$U_0=3/4$')
    axes[0, 0].axhline(1. / solver.gamma, color='C4', ls=':', lw=1.2, label=r'$1/\gamma$')
    axes[0, 0].legend(frameon=False)

    t = solver.time_at_front_radius(shock_radius)
    reference_radius = reference.shock_radius(t) if reference is not None else 0.
    r = np.linspace(0., 1.1 * max(shock_radius, reference_radius), 1000)
    physical = solver.solve(r, t)
    reference_physical = reference.solve(r, t) if reference is not None else {}
    physical_panels = (
        (r'density $\rho$ [g/cm$^3$]', 'log', (('density', None, 'k'),)),
        (r'velocity $u$ [cm/s]', 'linear', (('velocity', None, 'k'),)),
        (r'temperature $T$ [K]', 'log', (('temperature', None, 'k'),)),
        (r'pressure [erg/cm$^3$]', 'log', (('pressure', 'gas $p$', 'k'), ('radiation_pressure', 'radiation $aT^4/3$', 'C1'))),
    )
    for ax, (title, yscale, curves) in zip(axes[1], physical_panels):
        for key, label, color in curves:
            ax.plot(r / AU, physical[key], color=color, lw=1.2, label=label)
            if key in reference_physical:
                ax.plot(r / AU, reference_physical[key], **NO_RADIATION_STYLE)
        ax.axvline(solver.shock_radius(t) / AU, color='C3', ls=':', lw=1.2)
        if reference is not None:
            ax.axvline(reference_radius / AU, color=NO_RADIATION_STYLE['color'], ls=':', lw=1.2)
        ax.set(yscale=yscale, xlabel='$r$ [au]', title=title)
        if len(curves) > 1:
            ax.legend(frameon=False, loc='lower left')
    title = (f"{name}: similarity profiles (top) and physical profiles (bottom) at t = {t / HOUR:.4g} h, "
             f"shock at R = {shock_radius / AU:.4g} au")
    if reference is not None:
        add_no_radiation_legend(fig, heat_front=False)
        title += f" and at {reference_radius / AU:.4g} au without radiation"
    fig.suptitle(title)
    show_or_save(fig, filename)


def make_figures():
    """The figures of all cases, in figures/."""
    for name in CASES:
        plot_self_similar_profiles_and_integration_path(name, filename=FIGURES / f'fig_{name}_profiles.png')
        plot_trials_around_root(name, filename=FIGURES / f'fig_{name}_trials.png')
        plot_physical_profiles(name, filename=FIGURES / f'fig_{name}_physical.png')
    for name in ADIABATIC_CASES:
        plot_adiabatic_profiles(name, filename=FIGURES / f'fig_{name}_profiles.png')


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    make_figures()
