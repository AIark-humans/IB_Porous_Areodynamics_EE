# Porous Airfoil Aerodynamics — OpenFOAM Workflow

This repository contains an early public solver-workflow snapshot for my extended essay on surface porosity and aerodynamic efficiency. It includes case templates, scripts, and diagnostic outputs.

The public snapshot is incomplete: its [solver diagnostic CSV](results/polars.csv) contains one completed solid-airfoil case and incomplete porous cases. The illustrative graphics under [results/figures/](results/figures/) are demonstration plots, not converged CFD results. The current public runner also requires a missing configuration module. The archive does not establish the final study's conclusions.

## Repository structure

| Folder | Purpose |
| --- | --- |
| [`case_template/`](case_template/) | Solver case templates |
| [`scripts/`](scripts/) | Sweep and analysis workflow |
| [`results/`](results/) | Diagnostic data and illustrative figures |
