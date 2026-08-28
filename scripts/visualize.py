from __future__ import annotations

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts.foam_io import latest_time_dir, load_mesh, parse_uniform_or_scalar_field, parse_vector_field
from scripts.paths import FIGURES, RESULTS, case_dir

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.tri import Triangulation
except ImportError:  # pragma: no cover
    plt = None


def _need_mpl() -> None:
    if plt is None:
        raise SystemExit(
            "matplotlib is required for figures.\n"
            "  python -m pip install matplotlib\n"
        )


def read_polars(path: Path = None) -> List[dict]:
    path = path or (RESULTS / "polars.csv")
    if not path.is_file():
        raise SystemExit(f"Missing {path}. Run: python scripts/collect_results.py")
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("aoa_deg", "Cl", "Cd", "Cl_Cd", "Cl_wall", "Cd_wall"):
            if r.get(k) not in (None, ""):
                try:
                    r[k] = float(r[k])
                except ValueError:
                    r[k] = None
            else:
                r[k] = None
    return rows


def _grouped(rows: List[dict]) -> Dict[str, List[dict]]:
    g = defaultdict(list)
    for r in rows:
        if r.get("Cl") is None or r.get("Cd") is None:
            continue
        g[r["material"]].append(r)
    for mat in g:
        g[mat].sort(key=lambda r: r["aoa_deg"])
    return g


def plot_geometry() -> Path:
    _need_mpl()
    from scripts.make_mesh import build_geometry

    geo = build_geometry()
    xy = geo["xy"]
    teu, tel, le, ole, oteu, otel = xy[0], xy[1], xy[2], xy[3], xy[4], xy[5]
    c = geo["c"]
    fig, ax = plt.subplots(figsize=(8.0, 3.2), constrained_layout=True)
    mid_u = geo["mid_u"]
    mid_l = geo["mid_l"]
    mid_ou = geo["mid_ou"]
    mid_ol = geo["mid_ol"]
    xu = [le[0]] + [p[0] for p in mid_u] + [teu[0]]
    yu = [le[1]] + [p[1] for p in mid_u] + [teu[1]]
    xl = [le[0]] + [p[0] for p in mid_l] + [tel[0]]
    yl = [le[1]] + [p[1] for p in mid_l] + [tel[1]]
    oxu = [ole[0]] + [p[0] for p in mid_ou] + [oteu[0]]
    oyu = [ole[1]] + [p[1] for p in mid_ou] + [oteu[1]]
    oxl = [ole[0]] + [p[0] for p in mid_ol] + [otel[0]]
    oyl = [ole[1]] + [p[1] for p in mid_ol] + [otel[1]]
    ax.fill(xu + xl[::-1], yu + yl[::-1], color="#cccccc", label="solid core")
    ax.plot(xu, yu, "k-", lw=1.0)
    ax.plot(xl, yl, "k-", lw=1.0)
    ax.plot(oxu, oyu, color="C0", lw=1.2, label="coating outer")
    ax.plot(oxl, oyl, color="C0", lw=1.2)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("NACA 0012 with porous coating layer")
    ax.set_xlim(-c * 1.15, c * 0.15)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "geometry_coating.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_polars(rows: List[dict], demo: bool = False) -> List[Path]:
    _need_mpl()
    FIGURES.mkdir(parents=True, exist_ok=True)
    groups = _grouped(rows)
    if not groups:
        print("No completed coefficient rows to plot.")
        return []

    colors = plt.cm.viridis
    mats = list(groups)
    files = []

    def style(i, n):
        return {"color": colors(0.15 + 0.75 * i / max(n - 1, 1)), "marker": "o", "lw": 1.6, "ms": 4}

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0), constrained_layout=True)
    titles = (r"$C_L(\alpha)$", r"$C_D(\alpha)$", r"$C_L/C_D(\alpha)$")
    keys = ("Cl", "Cd", "Cl_Cd")
    for ax, title, key in zip(axes, titles, keys):
        for i, mat in enumerate(mats):
            xs = [r["aoa_deg"] for r in groups[mat] if r.get(key) is not None]
            ys = [r[key] for r in groups[mat] if r.get(key) is not None]
            lbl = "solid baseline" if mat == "solid" else rf"$\phi={mat}$"
            kw = style(i, len(mats))
            if mat == "solid":
                kw.update(color="k", marker="s", lw=2.0)
            ax.plot(xs, ys, label=lbl, **kw)
        ax.set_xlabel(r"Angle of attack $\alpha$ [deg]")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    if demo:
        fig.suptitle("DEMO — not CFD results", color="crimson", fontsize=11)
    p = FIGURES / "polars_cl_cd_ld.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    files.append(p)

    fig, ax = plt.subplots(figsize=(6.2, 5.0), constrained_layout=True)
    for i, mat in enumerate(mats):
        xs = [r["Cd"] for r in groups[mat]]
        ys = [r["Cl"] for r in groups[mat]]
        lbl = "solid baseline" if mat == "solid" else rf"$\phi={mat}$"
        kw = style(i, len(mats))
        if mat == "solid":
            kw.update(color="k", marker="s", lw=2.0)
        ax.plot(xs, ys, label=lbl, **kw)
    ax.set_xlabel(r"$C_D$")
    ax.set_ylabel(r"$C_L$")
    ax.set_title("Drag polar")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    if demo:
        ax.set_title("Drag polar (DEMO — not CFD)")
    p = FIGURES / "drag_polar.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    files.append(p)
    return files


def _airfoil_cp(case: Path) -> Optional[Tuple[List[float], List[float]]]:
    mesh = load_mesh(case)
    patch = mesh["boundary"].get("airfoil")
    if not patch:
        return None
    tdir = latest_time_dir(case)
    p = parse_uniform_or_scalar_field(tdir / "p", mesh["n_cells"])
    start = patch["startFace"]
    n = patch["nFaces"]
    q = 0.5 * config.U_INF ** 2  # kinematic Cp, solver rho=1
    xs, cps = [], []
    for fi in range(start, start + n):
        ids = mesh["faces"][fi]
        pts = [mesh["points"][i] for i in ids]
        fx = sum(pt[0] for pt in pts) / len(pts)
        fy = sum(pt[1] for pt in pts) / len(pts)
        if abs(pts[0][2] - pts[1][2]) < 1e-12 and len({pt[2] for pt in pts}) == 1:
            continue  # skip spanwise-constant faces
        owner = mesh["owner"][fi]
        cp = float(p[owner]) / q
        xs.append(fx / config.CHORD)
        cps.append(cp)
    return xs, cps


def plot_cp(cases: List[Tuple[str, Path]], out: Path) -> Optional[Path]:
    _need_mpl()
    fig, ax = plt.subplots(figsize=(7.2, 4.4), constrained_layout=True)
    drew = False
    for label, case in cases:
        if not (case / "constant" / "polyMesh" / "points").is_file():
            continue
        try:
            xs, cps = _airfoil_cp(case)
        except Exception as exc:
            print(f"  Cp skipped for {case.name}: {exc}")
            continue
        if not xs:
            continue
        order = sorted(range(len(xs)), key=lambda i: xs[i])
        ax.plot([xs[i] for i in order], [cps[i] for i in order], lw=1.2, label=label)
        drew = True
    if not drew:
        plt.close(fig)
        return None
    ax.invert_yaxis()
    ax.set_xlabel(r"$x/c$")
    ax.set_ylabel(r"$C_p$")
    ax.set_title("Surface pressure coefficient")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_field(case: Path, field: str, out: Path, title: str) -> Optional[Path]:
    _need_mpl()
    if not (case / "constant" / "polyMesh" / "points").is_file():
        return None
    mesh = load_mesh(case)
    tdir = latest_time_dir(case)
    cx, cy = [], []
    for c in mesh["centres"]:
        cx.append(c[0])
        cy.append(c[1])
    if field == "Umag":
        U = parse_vector_field(tdir / "U", mesh["n_cells"])
        val = [math.sqrt(u[0] ** 2 + u[1] ** 2 + u[2] ** 2) for u in U]
        cbar = r"$|U|$ [m/s]"
    else:
        val = parse_uniform_or_scalar_field(tdir / "p", mesh["n_cells"])
        cbar = r"$p/\rho$ [m$^2$/s$^2$]"
    # near-field window
    c = config.CHORD
    keep = [(x, y, v) for x, y, v in zip(cx, cy, val) if -1.5 * c <= x <= 2.0 * c and abs(y) <= 1.2 * c]
    if len(keep) < 10:
        return None
    xs = [k[0] / c for k in keep]
    ys = [k[1] / c for k in keep]
    vs = [k[2] for k in keep]
    fig, ax = plt.subplots(figsize=(8.0, 3.6), constrained_layout=True)
    sc = ax.tripcolor(xs, ys, vs, shading="gouraud", cmap="coolwarm" if field == "p" else "viridis")
    fig.colorbar(sc, ax=ax, label=cbar)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x/c$")
    ax.set_ylabel(r"$y/c$")
    ax.set_title(title)
    ax.set_xlim(-0.6, 1.8)
    ax.set_ylim(-0.6, 0.6)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def write_paraview_script(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        '''\
# Slice |U| + streamlines. Open case.foam, then Run Macro.
from paraview.simple import (
    GetActiveViewOrCreate, GetActiveSource, ColorBy,
    Show, Hide, GetColorTransferFunction, Render,
    Slice, Calculator, StreamTracer, Line,
)

src = GetActiveSource()
view = GetActiveViewOrCreate("RenderView")
view.InteractionMode = "2D"
display = Show(src, view)
ColorBy(display, ("POINTS", "U", "Magnitude"))
uLUT = GetColorTransferFunction("U")
display.SetScalarBarVisibility(view, True)

sl = Slice(Input=src)
sl.SliceType = "Plane"
sl.SliceType.Origin = [0.0, 0.0, 0.005]
sl.SliceType.Normal = [0.0, 0.0, 1.0]
Show(sl, view)
Hide(src, view)
ColorBy(Show(sl, view), ("POINTS", "U", "Magnitude"))

calc = Calculator(Input=sl)
calc.ResultArrayName = "Ux"
calc.Function = "U_X"
Show(calc, view)

# near-field streamlines
line = Line()
line.Point1 = [-0.3, -0.2, 0.005]
line.Point2 = [-0.3, 0.2, 0.005]
tracer = StreamTracer(Input=sl, SeedType="High Resolution Line Source")
tracer.SeedType.Point1 = line.Point1
tracer.SeedType.Point2 = line.Point2
tracer.SeedType.Resolution = 40
Show(tracer, view)
Render()
print("Slice coloured by |U| with streamlines.")
''',
        encoding="utf-8",
    )
    return path


def write_html(image_paths: List[Path], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cards = []
    for img in image_paths:
        rel = img.relative_to(path.parent).as_posix()
        cards.append(
            f'<figure><img src="{rel}" alt="{img.name}"/>'
            f"<figcaption>{img.name}</figcaption></figure>"
        )
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Porosity airfoil results</title>
  <style>
    body {{ font-family: Georgia, serif; margin: 2rem; background: #f6f6f4; color: #222; }}
    h1 {{ font-weight: normal; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1.2rem; }}
    figure {{ margin: 0; background: #fff; padding: 0.6rem; border: 1px solid #ddd; }}
    img {{ width: 100%; height: auto; display: block; }}
    figcaption {{ font-size: 0.85rem; margin-top: 0.4rem; }}
  </style>
</head>
<body>
  <h1>Porosity airfoil results</h1>
  <p><code>runs/&lt;case&gt;/case.foam</code> in ParaView for 2D slices.</p>
  <div class="grid">
    {''.join(cards)}
  </div>
</body>
</html>
"""
    path.write_text(html, encoding="utf-8")
    return path


def _pick_field_cases() -> List[Tuple[str, Path]]:
    wanted = [
        ("solid, 0 deg", case_dir(None, 0.0)),
        ("solid, 10 deg", case_dir(None, 10.0)),
    ]
    mid = None
    if config.POROSITIES:
        mid = float(config.POROSITIES[len(config.POROSITIES) // 2])
        wanted.append((rf"phi={mid:.2f}, 0 deg", case_dir(mid, 0.0)))
        wanted.append((rf"phi={mid:.2f}, 10 deg", case_dir(mid, 10.0)))
    return [(lab, p) for lab, p in wanted if (p / "constant" / "polyMesh" / "points").is_file()]


def _demo_rows() -> List[dict]:
    import math

    rows = []
    mats = ["solid"] + [f"{p:.2f}" for p in config.POROSITIES]
    aoas = list(range(int(config.AOA_MIN), int(config.AOA_MAX) + 1, int(config.AOA_STEP)))
    for im, mat in enumerate(mats):
        stall = 12.0 - 0.5 * im
        cla = 0.11 * (1.0 - 0.04 * im)
        cd0 = 0.010 + 0.004 * im
        for a in aoas:
            ar = math.radians(a)
            cl = cla * a
            if abs(a) > stall:
                cl *= stall / abs(a)
                cl *= 0.7 + 0.3 * math.cos(math.pi * (abs(a) - stall) / (60.0 - stall))
            cd = cd0 + 0.015 * (a / 10.0) ** 2 + 0.02 * max(0.0, abs(a) - stall)
            rows.append(
                {
                    "material": mat,
                    "aoa_deg": float(a),
                    "Cl": cl,
                    "Cd": cd,
                    "Cl_Cd": cl / cd if cd else None,
                }
            )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Plot polars and optional flow fields.")
    parser.add_argument(
        "--fields",
        action="store_true",
        help="Also render near-field p and |U| contours (slower).",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Plot placeholder polars (not CFD) to check matplotlib.",
    )
    args = parser.parse_args(argv)
    _need_mpl()
    FIGURES.mkdir(parents=True, exist_ok=True)

    csv_path = RESULTS / "polars.csv"
    if args.demo:
        rows = _demo_rows()
        print("DEMO figures — not CFD results. Re-run without --demo after the sweep.")
    else:
        if not csv_path.is_file():
            from scripts.collect_results import collect_rows, write_csv

            write_csv(csv_path, collect_rows())
        rows = read_polars(csv_path)
    images = [plot_geometry()]
    images.extend(plot_polars(rows, demo=args.demo))

    if not args.demo:
        field_cases = _pick_field_cases()
        cp = plot_cp(field_cases, FIGURES / "cp_compare.png")
        if cp:
            images.append(cp)

        if args.fields:
            for label, case in field_cases:
                safe = case.name
                for field, tag in (("p", "pressure"), ("Umag", "speed")):
                    out = FIGURES / f"{safe}_{tag}.png"
                    try:
                        p = plot_field(case, field, out, f"{tag}  ({label})")
                    except Exception as exc:
                        print(f"  field plot failed {case.name} {tag}: {exc}")
                        p = None
                    if p:
                        images.append(p)
    else:
        field_cases = []

    pv = write_paraview_script(RESULTS / "paraview_macro.py")
    html = write_html(images, RESULTS / "index.html")
    print("Figures:")
    for p in images:
        print(f"  {p}")
    print(f"ParaView macro: {pv}")
    print(f"Gallery:        {html}")
    print("Open a case in ParaView via runs/<case>/case.foam")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
