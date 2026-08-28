from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts.paths import (
    CASE_TEMPLATE,
    MESH_CASE,
    case_dir,
    foam_footer,
    foam_header,
    lift_drag_dirs,
    vec,
)
from scripts.permeability import darcy_forchheimer


def _copy_polyMesh(dest: Path) -> None:
    src = MESH_CASE / "constant" / "polyMesh"
    required = ("points", "faces", "owner", "neighbour", "boundary")
    missing = [n for n in required if not (src / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Mesh at {src} is incomplete (missing {', '.join(missing)}). "
            "From the blueCFD terminal run:\n"
            "  python3 scripts/run_sweep.py --smoke --rebuild-mesh"
        )
    out = dest / "constant" / "polyMesh"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(src, out)
    geom_src = MESH_CASE / "constant" / "geometry"
    if geom_src.is_dir():
        geom_dst = dest / "constant" / "geometry"
        if geom_dst.exists():
            shutil.rmtree(geom_dst)
        shutil.copytree(geom_src, geom_dst)


def _write_physical_properties(dest: Path) -> None:
    text = (
        foam_header("dictionary", "physicalProperties", "constant")
        + "viscosityModel  constant;\n\n"
        + f"nu              [0 2 -1 0 0 0 0] {config.NU};\n\n"
        + "rho             [1 -3 0 0 0 0 0] 1;\n"
        + foam_footer()
    )
    (dest / "constant" / "physicalProperties").write_text(text, encoding="utf-8")


def _write_fv_models(dest: Path, phi: Optional[float]) -> Optional[dict]:
    path = dest / "constant" / "fvModels"
    if phi is None:
        path.write_text(
            foam_header("dictionary", "fvModels", "constant")
            + "// solid baseline: no Darcy-Forchheimer\n"
            + foam_footer(),
            encoding="utf-8",
        )
        return None
    D, F, K = darcy_forchheimer(phi, config.PORE_DIAMETER)
    text = (
        foam_header("dictionary", "fvModels", "constant")
        + "porosity\n"
        + "{\n"
        + "    type            porosityForce;\n"
        + "\n"
        + "    porosityForceCoeffs\n"
        + "    {\n"
        + "        select          cellZone;\n"
        + "        cellZone        porousCoating;\n"
        + "\n"
        + "        type            DarcyForchheimer;\n"
        + "\n"
        + f"        d               ({D:.8e} {D:.8e} {D:.8e});\n"
        + f"        f               ({F:.8e} {F:.8e} {F:.8e});\n"
        + "\n"
        + "        coordinateSystem\n"
        + "        {\n"
        + "            type    cartesian;\n"
        + "            origin  (0 0 0);\n"
        + "            coordinateRotation\n"
        + "            {\n"
        + "                type    axesRotation;\n"
        + "                e1      (1 0 0);\n"
        + "                e2      (0 1 0);\n"
        + "            }\n"
        + "        }\n"
        + "    }\n"
        + "}\n"
        + foam_footer()
    )
    path.write_text(text, encoding="utf-8")
    return {"phi": phi, "D": D, "F": F, "K": K, "d_p": config.PORE_DIAMETER}


def _write_fields(dest: Path, ux: float, uy: float) -> None:
    zero = dest / "0"
    zero.mkdir(exist_ok=True)
    U = f"({ux:.8g} {uy:.8g} 0)"
    (zero / "U").write_text(
        foam_header("volVectorField", "U")
        + "dimensions      [0 1 -1 0 0 0 0];\n\n"
        + f"internalField   uniform {U};\n\n"
        + "boundaryField\n"
        + "{\n"
        + "    inlet\n"
        + "    {\n"
        + "        type            freestreamVelocity;\n"
        + "        freestreamValue $internalField;\n"
        + "        value           $internalField;\n"
        + "    }\n"
        + "    outlet\n"
        + "    {\n"
        + "        type            freestreamVelocity;\n"
        + "        freestreamValue $internalField;\n"
        + "        value           $internalField;\n"
        + "    }\n"
        + "    airfoil\n"
        + "    {\n"
        + "        type            noSlip;\n"
        + "    }\n"
        + "    frontAndBack\n"
        + "    {\n"
        + "        type            empty;\n"
        + "    }\n"
        + "}\n"
        + foam_footer(),
        encoding="utf-8",
    )
    (zero / "p").write_text(
        foam_header("volScalarField", "p")
        + "dimensions      [0 2 -2 0 0 0 0];\n\n"
        + "internalField   uniform 0;\n\n"
        + "boundaryField\n"
        + "{\n"
        + "    inlet\n"
        + "    {\n"
        + "        type            freestreamPressure;\n"
        + "        freestreamValue $internalField;\n"
        + "        value           $internalField;\n"
        + "    }\n"
        + "    outlet\n"
        + "    {\n"
        + "        type            freestreamPressure;\n"
        + "        freestreamValue $internalField;\n"
        + "        value           $internalField;\n"
        + "    }\n"
        + "    airfoil\n"
        + "    {\n"
        + "        type            zeroGradient;\n"
        + "    }\n"
        + "    frontAndBack\n"
        + "    {\n"
        + "        type            empty;\n"
        + "    }\n"
        + "}\n"
        + foam_footer(),
        encoding="utf-8",
    )
    nu_tilda = 4.0 * config.NU
    (zero / "nuTilda").write_text(
        foam_header("volScalarField", "nuTilda")
        + "dimensions      [0 2 -1 0 0 0 0];\n\n"
        + f"internalField   uniform {nu_tilda:.8g};\n\n"
        + "boundaryField\n"
        + "{\n"
        + "    inlet\n"
        + "    {\n"
        + "        type            freestream;\n"
        + f"        freestreamValue uniform {nu_tilda:.8g};\n"
        + f"        value           uniform {nu_tilda:.8g};\n"
        + "    }\n"
        + "    outlet\n"
        + "    {\n"
        + "        type            freestream;\n"
        + f"        freestreamValue uniform {nu_tilda:.8g};\n"
        + f"        value           uniform {nu_tilda:.8g};\n"
        + "    }\n"
        + "    airfoil\n"
        + "    {\n"
        + "        type            fixedValue;\n"
        + "        value           uniform 0;\n"
        + "    }\n"
        + "    frontAndBack\n"
        + "    {\n"
        + "        type            empty;\n"
        + "    }\n"
        + "}\n"
        + foam_footer(),
        encoding="utf-8",
    )
    (zero / "nut").write_text(
        foam_header("volScalarField", "nut")
        + "dimensions      [0 2 -1 0 0 0 0];\n\n"
        + f"internalField   uniform {nu_tilda:.8g};\n\n"
        + "boundaryField\n"
        + "{\n"
        + "    inlet\n"
        + "    {\n"
        + "        type            freestream;\n"
        + f"        freestreamValue uniform {nu_tilda:.8g};\n"
        + f"        value           uniform {nu_tilda:.8g};\n"
        + "    }\n"
        + "    outlet\n"
        + "    {\n"
        + "        type            freestream;\n"
        + f"        freestreamValue uniform {nu_tilda:.8g};\n"
        + f"        value           uniform {nu_tilda:.8g};\n"
        + "    }\n"
        + "    airfoil\n"
        + "    {\n"
        + "        type            nutUSpaldingWallFunction;\n"
        + "        value           uniform 0;\n"
        + "    }\n"
        + "    frontAndBack\n"
        + "    {\n"
        + "        type            empty;\n"
        + "    }\n"
        + "}\n"
        + foam_footer(),
        encoding="utf-8",
    )
    for stale in ("k", "omega"):
        p = zero / stale
        if p.is_file():
            p.unlink()


def _write_control_and_functions(dest: Path, aoa: float) -> None:
    lift, drag = lift_drag_dirs(aoa)
    aref = config.CHORD * config.SPAN
    cofR = (-0.75 * config.CHORD, 0.0, 0.5 * config.SPAN)

    control = (
        foam_header("dictionary", "controlDict", "system")
        + "application     foamRun;\n\n"
        + "solver          incompressibleFluid;\n\n"
        + "startFrom       startTime;\n\n"
        + "startTime       0;\n\n"
        + "stopAt          endTime;\n\n"
        + f"endTime         {config.END_TIME};\n\n"
        + "deltaT          1;\n\n"
        + "writeControl    timeStep;\n\n"
        + f"writeInterval   {config.WRITE_INTERVAL};\n\n"
        + f"purgeWrite      {config.PURGE_WRITE};\n\n"
        + "writeFormat     ascii;\n\n"
        + "writePrecision  8;\n\n"
        + "writeCompression off;\n\n"
        + "timeFormat      general;\n\n"
        + "timePrecision   8;\n\n"
        + "runTimeModifiable true;\n\n"
        + "functions\n"
        + "{\n"
        + "    forces\n"
        + "    {\n"
        + "        type            forces;\n"
        + '        libs            ("libforces.so");\n'
        + "        writeControl    timeStep;\n"
        + "        writeInterval   1;\n"
        + "        patches         (airfoil);\n"
        + "        rho             rhoInf;\n"
        + f"        rhoInf          {config.RHO};\n"
        + f"        CofR            {vec(cofR)};\n"
        + "        log             true;\n"
        + "    }\n\n"
        + "    forceCoeffs\n"
        + "    {\n"
        + "        type            forceCoeffs;\n"
        + '        libs            ("libforces.so");\n'
        + "        writeControl    timeStep;\n"
        + "        writeInterval   1;\n"
        + "        patches         (airfoil);\n"
        + "        rho             rhoInf;\n"
        + f"        rhoInf          {config.RHO};\n"
        + f"        magUInf         {config.U_INF};\n"
        + f"        lRef            {config.CHORD};\n"
        + f"        Aref            {aref};\n"
        + f"        liftDir         {vec(lift)};\n"
        + f"        dragDir         {vec(drag)};\n"
        + "        pitchAxis       (0 0 1);\n"
        + f"        CofR            {vec(cofR)};\n"
        + "        log             true;\n"
        + "    }\n"
        + "}\n"
        + foam_footer()
    )
    (dest / "system" / "controlDict").write_text(control, encoding="utf-8")


def _write_fv_constraints(dest: Path) -> None:
    u_max = 5.0 * config.U_INF
    p_lim = 10.0 * config.U_INF ** 2
    text = (
        foam_header("dictionary", "fvConstraints", "system")
        + "limitU\n"
        + "{\n"
        + "    type            limitMag;\n"
        + "    select          all;\n"
        + "    field           U;\n"
        + f"    max             {u_max:.8g};\n"
        + "}\n\n"
        + "limitp\n"
        + "{\n"
        + "    type            limitPressure;\n"
        + f"    min             {-p_lim:.8g};\n"
        + f"    max             {p_lim:.8g};\n"
        + "}\n"
        + foam_footer()
    )
    (dest / "system" / "fvConstraints").write_text(text, encoding="utf-8")


def write_case(phi: Optional[float], aoa: float, ux: float, uy: float) -> Path:
    dest = case_dir(phi, aoa)
    dest.mkdir(parents=True, exist_ok=True)

    for sub in ("constant", "system", "0"):
        (dest / sub).mkdir(exist_ok=True)

    shutil.copy2(
        CASE_TEMPLATE / "constant" / "momentumTransport",
        dest / "constant" / "momentumTransport",
    )
    shutil.copy2(
        CASE_TEMPLATE / "constant" / "coordinateSystems",
        dest / "constant" / "coordinateSystems",
    )
    shutil.copy2(CASE_TEMPLATE / "system" / "fvSchemes", dest / "system" / "fvSchemes")
    shutil.copy2(CASE_TEMPLATE / "system" / "fvSolution", dest / "system" / "fvSolution")

    _copy_polyMesh(dest)
    _write_physical_properties(dest)
    coeffs = _write_fv_models(dest, phi)
    _write_fields(dest, ux, uy)
    _write_control_and_functions(dest, aoa)
    _write_fv_constraints(dest)

    (dest / "case.foam").write_text("", encoding="utf-8")  # ParaView case marker

    info = {
        "phi": phi,
        "aoa_deg": aoa,
        "U": [ux, uy, 0.0],
        "U_inf": config.U_INF,
        "chord": config.CHORD,
        "span": config.SPAN,
        "nu": config.NU,
        "rho_ref": config.RHO,
        "porous": coeffs,
    }
    (dest / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    if coeffs:
        (dest / "porousCoeffs.json").write_text(json.dumps(coeffs, indent=2), encoding="utf-8")
    elif (dest / "porousCoeffs.json").exists():
        (dest / "porousCoeffs.json").unlink()
    return dest
