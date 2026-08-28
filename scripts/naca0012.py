from __future__ import annotations

import math
from typing import List, Sequence, Tuple

Point = Tuple[float, float]


def naca4_thickness(x: float, t: float = 0.12, closed_te: bool = True) -> float:
    a4 = -0.1036 if closed_te else -0.1015
    return 5.0 * t * (
        0.2969 * math.sqrt(max(x, 0.0))
        - 0.1260 * x
        - 0.3516 * x ** 2
        + 0.2843 * x ** 3
        + a4 * x ** 4
    )


def cosine_spacing(n: int) -> List[float]:
    if n < 3:
        raise ValueError("Need at least 3 airfoil stations.")
    return [0.5 * (1.0 - math.cos(math.pi * i / (n - 1))) for i in range(n)]


def naca0012_surfaces(
    chord: float,
    n: int,
    te_gap: float,
) -> Tuple[List[Point], List[Point]]:
    # TE at x=0, LE at x=-chord. te_gap keeps TE vertices distinct.
    xs = cosine_spacing(n)
    upper: List[Point] = []
    lower: List[Point] = []
    last = n - 1
    for i, x in enumerate(xs):
        yt = naca4_thickness(x) * chord
        if i == last:
            yt = max(yt, te_gap)
        elif i == 0:
            yt = 0.0
        X = (x - 1.0) * chord
        upper.append((X, yt))
        lower.append((X, -yt))
    return upper, lower


def _unit(vx: float, vy: float) -> Point:
    mag = math.hypot(vx, vy)
    if mag < 1e-16:
        return (0.0, 0.0)
    return (vx / mag, vy / mag)


def offset_polyline(points: Sequence[Point], distance: float, outward_sign: float) -> List[Point]:
    # outward_sign: +1 upper (+y), -1 lower (-y)
    n = len(points)
    offset: List[Point] = []
    for i, (x, y) in enumerate(points):
        if i == 0:
            tx, ty = points[1][0] - x, points[1][1] - y
        elif i == n - 1:
            tx, ty = x - points[i - 1][0], y - points[i - 1][1]
        else:
            tx, ty = points[i + 1][0] - points[i - 1][0], points[i + 1][1] - points[i - 1][1]
        ux, uy = _unit(tx, ty)
        nx, ny = -uy, ux  # left normal of LE->TE tangent
        if ny * outward_sign < 0:
            nx, ny = -nx, -ny
        offset.append((x + distance * nx, y + distance * ny))
    return offset


def closed_loop(upper: Sequence[Point], lower: Sequence[Point]) -> List[Point]:
    loop = list(reversed(upper)) + list(lower[1:])
    if loop[0] != loop[-1]:
        loop.append(loop[0])
    return loop
