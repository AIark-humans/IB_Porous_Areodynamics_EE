# Porous Airfoil Aerodynamics

How does adding porosity to an airfoil change its lift and drag? I used OpenFOAM to investigate this question for my International Baccalaureate (IB) Physics Extended Essay. This repository preserves an early version of the solver setup.

## What I did

I built simulation case templates and scripts for varying the porous layer and angle of attack.

<p align="center">
  <img src="results/figures/geometry_coating.png" alt="Illustrative geometry and coating diagram, not a converged simulation" width="640">
</p>

## Archived solver diagnostics

The diagnostic table contains one completed solid-airfoil case. The porous cases are incomplete, and the figures illustrate the geometry and workflow. Running the sweep requires the missing `config` module. The final essay’s dataset is outside this archive.

[Case templates](case_template/) · [Scripts](scripts/) · [Solver diagnostics](results/polars.csv)
