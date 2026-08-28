from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable, Optional

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
CASE_TEMPLATE = ROOT / "case_template"
RUNS = ROOT / "runs"
MESH_CASE = RUNS / "_mesh"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


FOAM_BANNER = r"""/*--------------------------------*- C++ -*----------------------------------*\
  =========                 |
  \\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox
   \\    /   O peration     | Website:  https://openfoam.org
    \\  /    A nd           | Version:  12
     \\/     M anipulation  |
\*---------------------------------------------------------------------------*/
"""


def foam_header(cls: str, obj: str, location: str = "") -> str:
    loc = f'    location    "{location}";\n' if location else ""
    return (
        FOAM_BANNER
        + "FoamFile\n"
        + "{\n"
        + "    format      ascii;\n"
        + f"    class       {cls};\n"
        + loc
        + f"    object      {obj};\n"
        + "}\n"
        + "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //\n\n"
    )


def foam_footer() -> str:
    return "\n// ************************************************************************* //\n"


def vec(values: Iterable[float]) -> str:
    return "(" + " ".join(f"{v:.8g}" for v in values) + ")"


def aoa_to_velocity(U: float, aoa_deg: float) -> tuple:
    a = math.radians(aoa_deg)
    return U * math.cos(a), U * math.sin(a)


def lift_drag_dirs(aoa_deg: float) -> tuple:
    a = math.radians(aoa_deg)
    drag = (math.cos(a), math.sin(a), 0.0)  # freestream
    lift = (-math.sin(a), math.cos(a), 0.0)  # 90 deg CCW in x-y
    return lift, drag


def case_name(phi: Optional[float], aoa: float) -> str:
    aoa_tag = f"aoa{aoa:+06.1f}".replace("+", "p").replace("-", "m")
    if phi is None:
        return f"solid_{aoa_tag}"
    return f"phi{phi:.2f}_{aoa_tag}"


def case_dir(phi: Optional[float], aoa: float) -> Path:
    return RUNS / case_name(phi, aoa)


def aoa_list(quick: bool = False, smoke: bool = False):
    import config

    if smoke:
        return [0.0]
    if quick:
        angles = [float(a) for a in config.AOA_QUICK]
    else:
        n = int(round((config.AOA_MAX - config.AOA_MIN) / config.AOA_STEP))
        angles = [config.AOA_MIN + i * config.AOA_STEP for i in range(n + 1)]
    # |AOA| order so later angles can seed from a nearby completed case.
    return sorted(angles, key=lambda a: (abs(a), a))


def material_list(smoke: bool = False):
    import config

    mats = []
    if config.INCLUDE_SOLID_BASELINE:
        mats.append(None)
    if smoke:
        mats.append(float(config.SMOKE_POROSITY))
        return mats
    mats.extend(float(p) for p in config.POROSITIES)
    return mats


def turbulence_inlet(U: float, chord: float, I: float, l_frac: float) -> tuple:
    k = 1.5 * (I * U) ** 2
    Cmu = 0.09
    L = l_frac * chord
    omega = math.sqrt(k) / ((Cmu ** 0.25) * L)
    nut = k / omega if omega > 0 else 0.0
    return k, omega, nut
