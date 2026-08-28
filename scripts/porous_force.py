from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts.foam_io import latest_time_dir, load_mesh, parse_vector_field
from scripts.paths import lift_drag_dirs


def porous_force(case: Path) -> Optional[dict]:
    coeffs_path = case / "porousCoeffs.json"
    if not coeffs_path.is_file():
        return None
    coeffs = json.loads(coeffs_path.read_text(encoding="utf-8"))
    D = float(coeffs["D"])
    F = float(coeffs["F"])
    mesh = load_mesh(case)
    zone = mesh["zones"].get("porousCoating", [])
    if not zone:
        return {"Fx": 0.0, "Fy": 0.0, "Fz": 0.0, "n_cells": 0}

    tdir = latest_time_dir(case)
    U = parse_vector_field(tdir / "U", mesh["n_cells"])
    nu = config.NU
    rho_s = 1.0  # kinematic solver density
    fx = fy = fz = 0.0
    for c in zone:
        ux, uy, uz = U[c]
        speed = math.sqrt(ux * ux + uy * uy + uz * uz)
        vol = mesh["volumes"][c]
        # + (mu D U + 0.5 rho F |U| U) V  force on the coating
        visc = nu * D
        inert = 0.5 * rho_s * F * speed
        coeff = visc + inert
        fx += coeff * ux * vol
        fy += coeff * uy * vol
        fz += coeff * uz * vol

    rho = config.RHO  # kinematic -> physical, same rhoInf as forceCoeffs
    return {
        "Fx": rho * fx,
        "Fy": rho * fy,
        "Fz": rho * fz,
        "n_cells": len(zone),
        "time": tdir.name,
    }


def porous_coeffs(case: Path, aoa: float, force: Optional[dict] = None) -> Optional[dict]:
    if force is None:
        force = porous_force(case)
    if force is None:
        return None
    lift_dir, drag_dir = lift_drag_dirs(aoa)
    F = (force["Fx"], force["Fy"], force["Fz"])
    Fl = F[0] * lift_dir[0] + F[1] * lift_dir[1] + F[2] * lift_dir[2]
    Fd = F[0] * drag_dir[0] + F[1] * drag_dir[1] + F[2] * drag_dir[2]
    qA = 0.5 * config.RHO * config.U_INF ** 2 * (config.CHORD * config.SPAN)
    return {
        "Cl_porous": Fl / qA,
        "Cd_porous": Fd / qA,
        **force,
    }
