from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts.naca0012 import naca0012_surfaces
from scripts.paths import MESH_CASE, foam_footer, foam_header


Z0 = 15  # vertex index offset for z = span


def _v(i: int, z: int = 0) -> int:
    return i + (Z0 if z else 0)


def _pt(p, z: float) -> str:
    return f"    ({p[0]:.8f} {p[1]:.8f} {z:.8f})"


def _face(a: int, b: int, c: int, d: int) -> str:
    return f"        ({a} {b} {c} {d})"


def _polyline_body(points, z: float) -> str:
    inner = " ".join(f"({x:.8f} {y:.8f} {z:.8f})" for x, y in points)
    return f"        ( {inner} )"


def write_stl(path: Path, loop, z0: float, z1: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tris = []

    def add_tri(p1, p2, p3):
        ux = p2[0] - p1[0]
        uy = p2[1] - p1[1]
        uz = p2[2] - p1[2]
        vx = p3[0] - p1[0]
        vy = p3[1] - p1[1]
        vz = p3[2] - p1[2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        tris.append((nx, ny, nz, p1, p2, p3))

    n = len(loop) - 1
    for i in range(n):
        x0, y0 = loop[i]
        x1, y1 = loop[i + 1]
        a = (x0, y0, z0)
        b = (x1, y1, z0)
        c = (x1, y1, z1)
        d = (x0, y0, z1)
        add_tri(a, b, c)
        add_tri(a, c, d)

    # Caps: fan about first point
    def cap(z, reverse=False):
        origin = (loop[0][0], loop[0][1], z)
        for i in range(1, n - 1):
            p2 = (loop[i][0], loop[i][1], z)
            p3 = (loop[i + 1][0], loop[i + 1][1], z)
            if reverse:
                add_tri(origin, p3, p2)
            else:
                add_tri(origin, p2, p3)

    cap(z0, reverse=True)
    cap(z1, reverse=False)

    lines = ["solid naca0012"]
    for nx, ny, nz, p1, p2, p3 in tris:
        lines.append(f"  facet normal {nx:.6e} {ny:.6e} {nz:.6e}")
        lines.append("    outer loop")
        for p in (p1, p2, p3):
            lines.append(f"      vertex {p[0]:.8f} {p[1]:.8f} {p[2]:.8f}")
        lines.append("    endloop")
        lines.append("  endfacet")
    lines.append("endsolid naca0012\n")
    path.write_text("\n".join(lines), encoding="ascii")


def build_geometry():
    c = config.CHORD
    t_coat = config.COATING_THICKNESS_CHORD * c
    # NACA 0012 LE radius ~1.1019 t^2 c; thicker parallel offset inverts cells.
    r_le = 1.1019 * (0.12 ** 2) * c
    if t_coat >= 0.8 * r_le:
        raise RuntimeError(
            f"COATING_THICKNESS_CHORD={config.COATING_THICKNESS_CHORD} "
            f"gives coating {t_coat:.4f} m, but the LE radius is {r_le:.4f} m. "
            "Lower COATING_THICKNESS_CHORD to <= 0.012."
        )
    te_gap = max(2.0e-4, 0.001 * c)
    R = config.FARFIELD_RADIUS_CHORD * c
    W = config.WAKE_LENGTH_CHORD * c
    upper, lower = naca0012_surfaces(c, config.N_AIRFOIL_POINTS, te_gap)
    # Same-x offset: wall-normal offset folds at the TE.
    off_u = [(p[0], p[1] + t_coat) for p in upper]
    off_l = [(p[0], p[1] - t_coat) for p in lower]

    le = (upper[0][0], 0.0)
    teu = upper[-1]
    tel = lower[-1]
    ole = (-c - t_coat, 0.0)
    oteu = (teu[0], teu[1] + t_coat)
    otel = (tel[0], tel[1] - t_coat)
    off_u[0] = ole
    off_l[0] = ole
    off_u[-1] = oteu
    off_l[-1] = otel
    mid_ou = off_u[1:-1]
    mid_ol = off_l[1:-1]
    if abs(oteu[1]) >= 0.9 * R or abs(otel[1]) >= 0.9 * R:
        raise RuntimeError("Coating offset reached the farfield; reduce thickness.")

    xy = [
        teu,  # 0 TEu
        tel,  # 1 TEl
        le,   # 2 LE
        ole,  # 3 oLE
        oteu, # 4 oTEu
        otel, # 5 oTEl
        (-R, 0.0),          # 6 farW
        (0.0, R),           # 7 farN
        (0.0, -R),          # 8 farS
        (W, R),             # 9 outN
        (W, -R),            # 10 outS
        (W, teu[1]),        # 11 outEu
        (W, tel[1]),        # 12 outEl
        (W, oteu[1]),       # 13 oOutU
        (W, otel[1]),       # 14 oOutL
    ]
    mid_u = upper[1:-1]
    mid_l = lower[1:-1]
    loop = list(reversed(upper)) + lower[1:]
    loop.append(loop[0])
    return {
        "xy": xy,
        "R": R,
        "mid_u": mid_u,
        "mid_l": mid_l,
        "mid_ou": mid_ou,
        "mid_ol": mid_ol,
        "loop": loop,
        "span": config.SPAN,
        "c": c,
    }


def blockMeshDict(geo) -> str:
    xy = geo["xy"]
    z1 = geo["span"]
    R = geo["R"]
    s2 = math.sqrt(2.0)

    n_c = config.N_CHORD
    n_t = config.N_COATING
    n_o = config.N_NORMAL_OUTER
    n_w = config.N_WAKE
    G = 50.0
    Wg = 2.0

    lines = [foam_header("dictionary", "blockMeshDict", "system")]
    lines.append("convertToMeters 1;\n")
    lines.append("vertices\n(")
    for p in xy:
        lines.append(_pt(p, 0.0))
    for p in xy:
        lines.append(_pt(p, z1))
    lines.append(");\n")

    def hex8(a, b, c, d, zone, nx, ny, gx, gy):
        z = [
            _v(a), _v(b), _v(c), _v(d),
            _v(a, 1), _v(b, 1), _v(c, 1), _v(d, 1),
        ]
        ids = " ".join(str(i) for i in z)
        zone_s = f"{zone} " if zone else ""
        return (
            f"    hex ({ids}) {zone_s}({nx} {ny} 1) "
            f"simpleGrading ({gx:g} {gy:g} 1)"
        )

    lines.append("blocks\n(")
    lines.append(hex8(2, 0, 4, 3, "porousCoating", n_c, n_t, 1, 1))
    lines.append(hex8(2, 3, 5, 1, "porousCoating", n_t, n_c, 1, 1))
    lines.append(hex8(3, 4, 7, 6, "", n_c, n_o, 1, G))
    lines.append(hex8(3, 6, 8, 5, "", n_o, n_c, G, 1))
    lines.append(hex8(0, 11, 13, 4, "", n_w, n_t, Wg, 1))
    lines.append(hex8(4, 13, 9, 7, "", n_w, n_o, Wg, G))
    lines.append(hex8(1, 5, 14, 12, "", n_t, n_w, 1, Wg))
    lines.append(hex8(5, 8, 10, 14, "", n_o, n_w, G, Wg))
    lines.append(hex8(0, 1, 12, 11, "", 1, n_w, 1, Wg))
    lines.append(");\n")

    def poly(v0, v1, pts):
        out = []
        for z in (0.0, z1):
            out.append(f"    polyLine {_v(v0, int(z > 0))} {_v(v1, int(z > 0))}")
            out.append(_polyline_body(pts, z))
        return out

    def arc(v0, v1, mid):
        out = []
        for z in (0.0, z1):
            out.append(
                f"    arc {_v(v0, int(z > 0))} {_v(v1, int(z > 0))} "
                f"({mid[0]:.8f} {mid[1]:.8f} {z:.8f})"
            )
        return out

    lines.append("edges\n(")
    lines.extend(poly(2, 0, geo["mid_u"]))
    lines.extend(poly(2, 1, geo["mid_l"]))
    lines.extend(poly(3, 4, geo["mid_ou"]))
    lines.extend(poly(3, 5, geo["mid_ol"]))
    lines.extend(arc(6, 7, (-R / s2, R / s2)))
    lines.extend(arc(6, 8, (-R / s2, -R / s2)))
    lines.append(");\n")

    lines.append("boundary\n(")
    lines.append("    airfoil")
    lines.append("    {")
    lines.append("        type wall;")
    lines.append("        faces")
    lines.append("        (")
    lines.append(_face(_v(2), _v(0), _v(0, 1), _v(2, 1)))
    lines.append(_face(_v(2), _v(1), _v(1, 1), _v(2, 1)))
    lines.append(_face(_v(0), _v(1), _v(1, 1), _v(0, 1)))
    lines.append("        );")
    lines.append("    }")
    lines.append("    inlet")
    lines.append("    {")
    lines.append("        type patch;")
    lines.append("        faces")
    lines.append("        (")
    lines.append(_face(_v(6), _v(7), _v(7, 1), _v(6, 1)))
    lines.append(_face(_v(6), _v(8), _v(8, 1), _v(6, 1)))
    lines.append(_face(_v(7), _v(9), _v(9, 1), _v(7, 1)))
    lines.append(_face(_v(8), _v(10), _v(10, 1), _v(8, 1)))
    lines.append("        );")
    lines.append("    }")
    lines.append("    outlet")
    lines.append("    {")
    lines.append("        type patch;")
    lines.append("        faces")
    lines.append("        (")
    lines.append(_face(_v(11), _v(13), _v(13, 1), _v(11, 1)))
    lines.append(_face(_v(13), _v(9), _v(9, 1), _v(13, 1)))
    lines.append(_face(_v(14), _v(12), _v(12, 1), _v(14, 1)))
    lines.append(_face(_v(10), _v(14), _v(14, 1), _v(10, 1)))
    lines.append(_face(_v(12), _v(11), _v(11, 1), _v(12, 1)))
    lines.append("        );")
    lines.append("    }")
    lines.append(");\n")
    lines.append("defaultPatch")
    lines.append("{")
    lines.append("    type empty;")
    lines.append("    name frontAndBack;")
    lines.append("}\n")
    lines.append(foam_footer())
    return "\n".join(lines)


def write_mesh_case(dest: Path = MESH_CASE) -> Path:
    geo = build_geometry()
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "system").mkdir(exist_ok=True)
    (dest / "constant" / "geometry").mkdir(parents=True, exist_ok=True)
    (dest / "system" / "blockMeshDict").write_text(blockMeshDict(geo), encoding="utf-8")
    (dest / "system" / "controlDict").write_text(
        foam_header("dictionary", "controlDict", "system")
        + "application     blockMesh;\n\n"
        + "startFrom       startTime;\n\n"
        + "startTime       0;\n\n"
        + "stopAt          endTime;\n\n"
        + "endTime         0;\n\n"
        + "deltaT          1;\n\n"
        + "writeControl    timeStep;\n\n"
        + "writeInterval   1;\n\n"
        + "purgeWrite      0;\n\n"
        + "writeFormat     ascii;\n\n"
        + "writePrecision  8;\n\n"
        + "writeCompression off;\n\n"
        + "timeFormat      general;\n\n"
        + "timePrecision   6;\n\n"
        + "runTimeModifiable true;\n"
        + foam_footer(),
        encoding="utf-8",
    )
    write_stl(dest / "constant" / "geometry" / "naca0012.stl", geo["loop"], 0.0, geo["span"])
    n_cells = (
        2 * config.N_CHORD * config.N_COATING
        + 2 * config.N_CHORD * config.N_NORMAL_OUTER
        + 2 * config.N_WAKE * config.N_COATING
        + 2 * config.N_WAKE * config.N_NORMAL_OUTER
        + config.N_WAKE
    )
    print(f"Wrote blockMeshDict to {dest}")
    print(f"Estimated cells: {n_cells}")
    return dest


def main() -> int:
    write_mesh_case()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
