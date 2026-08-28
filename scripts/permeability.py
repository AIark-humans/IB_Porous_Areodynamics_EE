# Ergun / Kozeny-Carman:
#   D = 150 (1-phi)^2 / (phi^3 d_p^2) = 1/K
#   F = 3.5 (1-phi) / (phi^3 d_p)
# OpenFOAM sink: S = -mu D U - 0.5 rho F |U| U  (0.5*F matches Ergun 1.75)

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Iterable, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config


PHI_MIN = 0.02
PHI_MAX = 0.90


def darcy_forchheimer(phi: float, d_p: float) -> tuple[float, float, float]:
    if phi <= 0.0 or phi >= 1.0:
        raise ValueError(
            f"Porosity phi={phi} is outside (0, 1). Use the solid baseline "
            "instead of phi=0; fully open (phi=1) is not a coating."
        )
    if phi < PHI_MIN:
        raise ValueError(
            f"Porosity phi={phi} is too small for Ergun/Kozeny-Carman "
            f"(minimum {PHI_MIN}). Use INCLUDE_SOLID_BASELINE instead."
        )
    if phi > PHI_MAX:
        raise ValueError(
            f"Porosity phi={phi} is too open for a packed-bed analogue "
            f"(maximum {PHI_MAX})."
        )
    if d_p <= 0.0:
        raise ValueError("PORE_DIAMETER must be positive.")

    one_m = 1.0 - phi
    phi3 = phi ** 3
    D = 150.0 * (one_m ** 2) / (phi3 * d_p ** 2)
    F = 3.5 * one_m / (phi3 * d_p)
    K = 1.0 / D
    return D, F, K


def conversion_rows(
    porosities: Optional[Iterable[float]] = None,
    d_p: Optional[float] = None,
    U: Optional[float] = None,
    nu: Optional[float] = None,
) -> List[dict]:
    porosities = list(config.POROSITIES if porosities is None else porosities)
    d_p = config.PORE_DIAMETER if d_p is None else d_p
    U = config.U_INF if U is None else U
    nu = config.NU if nu is None else nu
    rows = []
    for phi in porosities:
        D, F, K = darcy_forchheimer(phi, d_p)
        Re_p = U * d_p / nu
        rows.append(
            {
                "phi": phi,
                "d_p": d_p,
                "K": K,
                "D": D,
                "F": F,
                "Re_pore": Re_p,
            }
        )
    return rows


def format_table(rows) -> str:
    lines = [
        "phi      d_p [m]        K [m^2]         D [1/m^2]       F [1/m]         Re_pore",
        "-" * 86,
    ]
    for r in rows:
        lines.append(
            f"{r['phi']:<8.3f} {r['d_p']:<14.4e} {r['K']:<15.4e} "
            f"{r['D']:<15.4e} {r['F']:<15.4e} {r['Re_pore']:<8.1f}"
        )
    return "\n".join(lines)


def write_csv(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("phi,d_p_m,K_m2,D_1_per_m2,F_1_per_m,Re_pore\n")
        for r in rows:
            f.write(
                f"{r['phi']},{r['d_p']:.8e},{r['K']:.8e},"
                f"{r['D']:.8e},{r['F']:.8e},{r['Re_pore']:.6f}\n"
            )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Print porosity to Darcy-Forchheimer conversion table."
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=ROOT / "results" / "permeability_table.csv",
        help="CSV output path",
    )
    args = parser.parse_args(argv)
    rows = conversion_rows()
    print(format_table(rows))
    print()
    print("Re_pore = U_inf * d_p / nu; retain F when Re_pore is not << 1.")
    write_csv(args.csv, rows)
    print(f"Wrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
