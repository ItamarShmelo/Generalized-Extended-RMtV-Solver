# Generalized Extended RMtV Solver

Compute self-similar blast-wave profiles in a cold gas with **equilibrium radiation diffusion, radiation energy, and radiation pressure**. The solver supports planar, cylindrical, and spherical geometry and returns both physical profiles and dimensionless similarity variables.

![Computed spherical blast-wave profiles for density, velocity, temperature, and pressure. The shock lies inside the heat front, with a radiative precursor between them.](figures/spherical-quickstart.png)

*Case 6 at 5.767 h, when its shock reaches 1 au. The shaded band marks the radiative precursor, where diffusion heats the gas ahead of the shock.*

## Quick start

From the repository root, use uv to set up the locked Python 3.12 environment with plotting support.

```bash
uv sync --locked --extra examples
```

If you use pip, run `python -m pip install ".[examples]"` from an activated Python 3.12 environment. The solvers use NumPy and SciPy. The examples extra adds Matplotlib.

Save the following as `run_example.py` at the repository root and run `uv run --locked --extra examples python run_example.py`. In a pip environment, run `python run_example.py`. The example loads a stored numerical root so you can sample the profiles immediately.

```python
from examples import AU, HOUR, case_solver_with_stored_root, plot_physical_profiles, time_at_shock_radius
import numpy as np

solver = case_solver_with_stored_root("case_6")
t = time_at_shock_radius(solver, AU)      # shock at 1 au
r = np.linspace(0.0, 2.0 * AU, 801)      # radius in cm
profiles = solver.solve(r, t)

print(f"Time:       {t / HOUR:.3f} h")
print(f"Shock:      {solver.shock_radius(t) / AU:.3f} au")
print(f"Heat front: {solver.front_radius(t) / AU:.3f} au")
print(f"Density at the centre: {profiles['density'][0]:.3e} g/cm³")

plot_physical_profiles("case_6", solver=solver, filename="spherical-profiles.png")
```

Expect a time of **5.767 h**, a shock at **1.000 au**, a heat front at **1.619 au**, and a central density of **1.660e-08 g/cm³**. Open `spherical-profiles.png` for a six-panel comparison with the corresponding case in the limit of negligible radiation energy and pressure.

## Run the examples

```bash
uv run --locked --extra examples python examples.py
```

The examples are the seven benchmark cases of the accompanying paper. All have $\gamma=5/4$ and the released energy $E=10^{51}\,\mathrm{erg}/(2\,\mathrm{au})^{3-n}$ (per unit area in planar geometry, per unit length in cylindrical geometry), and their shocks reach 1 au after 5–7.5 hours.

| Geometry | Ideal gas, radiation diffusion | Power-law gas, radiation diffusion | Ideal gas, adiabatic with radiation pressure |
| --- | --- | --- | --- |
| Planar | `case_1` | `case_4` | |
| Cylindrical | `case_2` | `case_5` | |
| Spherical | `case_3` | `case_6` | `case_7` |

The ideal gas has $e=\mathcal{F}T$. The power-law gas has $e=\mathcal{F}T^{1.6}\rho^{-0.15}$ and the opacity $\kappa_t\propto T^{-\alpha}\rho^{1.2}$. Case 7 is Case 3 without diffusion. Each diffusion case generates physical profiles, dimensionless profiles with the integration path, and a plot of the root-search trials. Case 7 generates physical and dimensionless profiles in one figure. The parameters and stored roots are in [`examples.py`](examples.py): `CASES` holds Cases 1–6 and `ADIABATIC_CASES` holds Case 7.

## Build the package

```bash
uv build
```

The wheel installs both solver modules. The source distribution also includes the bundled example scripts and README figures.

## Solve with your own parameters

Create a solver and call `setup_solver()` once for each set of inputs. Allow one to two minutes for the root search in this spherical example, Case 6. Its grids bracket the root and give you a starting point for nearby parameters. A different case may need different brackets in heat-front position `xi_f` and log conduction coefficient `ln_b0`.

```python
from generalized_rmtv_solver import GeneralizedRMtVSolver
import numpy as np

AU = 1.495978707e13  # cm

solver = GeneralizedRMtVSolver(
    geometry="spherical",
    gamma=1.25,
    cal_F=1590818.9765121895, beta=1.6, mu=0.15,
    cal_G=1.8232664113571324e-13, lam=0.2,
    rho0=7.253952215342291e20, E=1e51,
)
solver.setup_solver(xi_f_grid=(1.6, 1.7), ln_b0_grid=np.linspace(10.3, 12.2, 39))

t = (AU / solver.zeta0) ** (1.0 / solver.delta)  # shock at 1 au
physical = solver.solve(np.linspace(0.0, 2.0 * AU, 801), t)
similarity = solver.calculate_self_similar_profiles(np.linspace(0.001, 2.0, 601))
```

The inputs use cgs with temperature in kelvin.

| Method | Result |
| --- | --- |
| `solve(r, t)` | Arrays for `density`, `velocity`, gas `pressure`, `temperature`, specific gas `internal_energy`, `radiation_energy_density`, `radiation_pressure`, and `radiation_flux`. Use a 1D array of nonnegative radii and a positive time. |
| `calculate_self_similar_profiles(xi)` | Dimensionless `U`, `G`, `Theta`, `W`, and `P` at `xi = r / R`, where `R` is the shock radius and `P` is the ratio of radiation energy density to gas pressure. |
| `shock_radius(t)`, `front_radius(t)` | Shock and heat-front radii at time `t`. |
| `time_at_front_radius(radius)` | Time at which the heat front reaches the requested radius. |

For the adiabatic gas–radiation solution, use [`GeneralizedSedovSolver`](generalized_sedov_solver.py) with the same gas and energy inputs and omit the opacity inputs `cal_G` and `lam`. It requires $\beta>1+3\mu$.

For an ideal gas with radiation pressure ($e=\mathcal{F}T$, $1<\gamma<4/3$), use `IdealGasAdiabaticSolver`. At the centre its density vanishes as $1/\ln(1/r)$ and its temperature stays finite. The following reproduces Case 7. The shock reaches 1 au at 5.370 h.

```python
from generalized_sedov_solver import IdealGasAdiabaticSolver

AU = 1.495978707e13  # cm

solver = IdealGasAdiabaticSolver(
    geometry="spherical", gamma=1.25, cal_F=45868385265.09254, rho0=3.876917401302671e22, E=1e51,
).setup_solver(ln_Pi_grid=[13.0, 14.0, 15.0])
t = solver.time_at_front_radius(AU)
physical = solver.solve([0.0, 0.5 * AU, 0.99 * AU, 1.01 * AU], t)
```

## Model and numerical method

The model extends the Reinicke–Meyer-ter-Vehn (RMtV) solution with equilibrium radiation energy density $aT^4$ and radiation pressure $aT^4/3$. It assumes a cold, stationary ambient gas with power-law density, an equation of state with power-law internal energy, and a power-law opacity. Diffusion produces a heat front ahead of the isothermal shock. [Reinicke and Meyer-ter-Vehn (1991)](https://doi.org/10.1063/1.857961)

![Schematic integration path in the similarity plane, from the heat front through the precursor and shock to the regular centre.](figures/fig_schematic.png)
