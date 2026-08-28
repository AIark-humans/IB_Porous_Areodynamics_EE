from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r"//.*?$", " ", text, flags=re.M)
    return text


def read_foam_tokens(path: Path) -> str:
    return _strip_comments(path.read_text(encoding="utf-8", errors="replace"))


def parse_paren_block(text: str, keyword: str) -> str:
    m = re.search(rf"\b{re.escape(keyword)}\b", text)
    if not m:
        raise KeyError(keyword)
    i = text.find("(", m.end())
    if i < 0:
        raise KeyError(f"{keyword} has no '('")
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return text[i + 1 : j]
    raise KeyError(f"{keyword} parentheses not closed")


def parse_vector_list(body: str) -> List[Tuple[float, float, float]]:
    pts = []
    for m in re.finditer(
        r"\(\s*([^\s()]+)\s+([^\s()]+)\s+([^\s()]+)\s*\)", body
    ):
        pts.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return pts


def parse_int_list(body: str) -> List[int]:
    return [int(x) for x in body.split() if re.fullmatch(r"-?\d+", x)]


def parse_face_list(body: str) -> List[List[int]]:
    faces = []
    for m in re.finditer(r"(\d+)\s*\(([^)]*)\)", body):
        ids = [int(x) for x in m.group(2).split() if x]
        faces.append(ids)
    return faces


def parse_internal_field_scalar(text: str) -> List[float]:
    if re.search(r"internalField\s+uniform\s+", text):
        m = re.search(r"internalField\s+uniform\s+([^\s;]+)", text)
        return ["UNIFORM", float(m.group(1))]  # type: ignore; caller supplies nCells
    m = re.search(
        r"internalField\s+nonuniform\s+List<scalar>\s*\n?\s*(\d+)\s*\((.*)\)",
        text,
        flags=re.S,
    )
    if not m:
        m2 = re.search(r"internalField\s+nonuniform\s+List<scalar>\s+(\d+)\s*\(", text)
        if not m2:
            raise ValueError("Could not parse scalar internalField")
        start = text.find("(", m2.end() - 1)
        depth = 0
        for j in range(start, len(text)):
            if text[j] == "(":
                depth += 1
            elif text[j] == ")":
                depth -= 1
                if depth == 0:
                    body = text[start + 1 : j]
                    return [float(x) for x in body.split() if x]
        raise ValueError("scalar list not closed")
    return [float(x) for x in m.group(2).split() if x]


def parse_internal_field_vector(text: str, n_cells: Optional[int] = None):
    m = re.search(r"internalField\s+uniform\s+\(\s*([^\)]+)\)", text)
    if m:
        comps = [float(x) for x in m.group(1).split()]
        if n_cells is None:
            return comps
        return [tuple(comps)] * n_cells
    key = "internalField"
    idx = text.find(key)
    if idx < 0:
        raise ValueError("no internalField")
    rest = text[idx:]
    m2 = re.search(r"List<vector>\s*(\d+)\s*\(", rest)
    if m2:
        start = rest.find("(", m2.end() - 1)
        depth = 0
        for j in range(start, len(rest)):
            if rest[j] == "(":
                depth += 1
            elif rest[j] == ")":
                depth -= 1
                if depth == 0:
                    return parse_vector_list(rest[start + 1 : j])
        raise ValueError("vector list not closed")
    return parse_vector_list(parse_paren_block(rest, "internalField"))


def parse_uniform_or_scalar_field(path: Path, n_cells: int) -> List[float]:
    text = read_foam_tokens(path)
    m = re.search(r"internalField\s+uniform\s+([^\s;]+)", text)
    if m:
        v = float(m.group(1))
        return [v] * n_cells
    m2 = re.search(r"List<scalar>\s*(\d+)\s*\(", text)
    if not m2:
        raise ValueError(f"Cannot parse scalar field {path}")
    start = text.find("(", m2.end() - 1)
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                vals = [float(x) for x in text[start + 1 : j].split() if x]
                if len(vals) != n_cells:
                    return vals
                return vals
    raise ValueError(f"Cannot parse scalar list in {path}")


def parse_vector_field(path: Path, n_cells: int) -> List[Tuple[float, float, float]]:
    text = read_foam_tokens(path)
    m = re.search(r"internalField\s+uniform\s+\(\s*([^\)]+)\)", text)
    if m:
        comps = tuple(float(x) for x in m.group(1).split())
        return [comps] * n_cells
    m2 = re.search(r"List<vector>\s*(\d+)\s*\(", text)
    if not m2:
        raise ValueError(f"Cannot parse vector field {path}")
    start = text.find("(", m2.end() - 1)
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return parse_vector_list(text[start + 1 : j])
    raise ValueError(f"Cannot parse vector list in {path}")


def latest_time_dir(case: Path) -> Path:
    times = []
    for p in case.iterdir():
        if not p.is_dir():
            continue
        try:
            t = float(p.name)
        except ValueError:
            continue
        if p.name in ("0", "0.orig"):
            continue
        times.append((t, p))
    if not times:
        if (case / "0").is_dir():
            return case / "0"
        raise FileNotFoundError(f"No time directories in {case}")
    times.sort()
    return times[-1][1]


def read_points(mesh: Path) -> List[Tuple[float, float, float]]:
    text = read_foam_tokens(mesh / "points")
    body = _list_body(text)
    return parse_vector_list(body)


def _list_body(text: str) -> str:
    m = re.search(r"(\d+)\s*\(", text)
    if not m:
        raise ValueError("no counted list")
    start = text.find("(", m.end() - 1)
    depth = 0
    for j in range(start, len(text)):
        if text[j] == "(":
            depth += 1
        elif text[j] == ")":
            depth -= 1
            if depth == 0:
                return text[start + 1 : j]
    raise ValueError("list not closed")


def read_faces(mesh: Path) -> List[List[int]]:
    text = read_foam_tokens(mesh / "faces")
    return parse_face_list(_list_body(text))


def read_label_list(path: Path) -> List[int]:
    text = read_foam_tokens(path)
    return parse_int_list(_list_body(text))


def read_cell_zones(mesh: Path) -> Dict[str, List[int]]:
    path = mesh / "cellZones"
    if not path.is_file():
        return {}
    text = read_foam_tokens(path)
    zones: Dict[str, List[int]] = {}
    for m in re.finditer(
        r"(\w+)\s*\{.*?cellLabels\s+List<label>\s*(\d+)\s*\((.*?)\);",
        text,
        flags=re.S,
    ):
        name = m.group(1)
        zones[name] = parse_int_list(m.group(3))
    if not zones:
        # alternate layout: name then { type cellZone; cellLabels ... }
        names = re.findall(r"\n([A-Za-z_]\w*)\s*\n\{", text)
        labels = re.findall(
            r"cellLabels\s+List<label>\s*\d+\s*\((.*?)\);", text, flags=re.S
        )
        for name, body in zip(names, labels):
            zones[name] = parse_int_list(body)
    return zones


def cell_centres_and_volumes(
    points: Sequence[Tuple[float, float, float]],
    faces: Sequence[Sequence[int]],
    owner: Sequence[int],
    neighbour: Sequence[int],
) -> Tuple[List[Tuple[float, float, float]], List[float]]:
    n_cells = max(owner) + 1 if owner else 0
    vols = [0.0] * n_cells
    cents = [(0.0, 0.0, 0.0)] * n_cells
    acc = [[0.0, 0.0, 0.0] for _ in range(n_cells)]
    wsum = [0.0] * n_cells

    def face_geom(ids):
        pts = [points[i] for i in ids]
        n = len(pts)
        c = (
            sum(p[0] for p in pts) / n,
            sum(p[1] for p in pts) / n,
            sum(p[2] for p in pts) / n,
        )
        area = [0.0, 0.0, 0.0]
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            ux, uy, uz = p0[0] - c[0], p0[1] - c[1], p0[2] - c[2]
            vx, vy, vz = p1[0] - c[0], p1[1] - c[1], p1[2] - c[2]
            area[0] += 0.5 * (uy * vz - uz * vy)
            area[1] += 0.5 * (uz * vx - ux * vz)
            area[2] += 0.5 * (ux * vy - uy * vx)
        return c, area

    def add_face(cell, fc, Sf, sign):
        contrib = (
            sign * fc[0] * Sf[0] + sign * fc[1] * Sf[1] + sign * fc[2] * Sf[2]
        ) / 3.0
        vols[cell] += contrib
        mag = (Sf[0] ** 2 + Sf[1] ** 2 + Sf[2] ** 2) ** 0.5
        acc[cell][0] += fc[0] * mag
        acc[cell][1] += fc[1] * mag
        acc[cell][2] += fc[2] * mag
        wsum[cell] += mag

    for fi, ids in enumerate(faces):
        fc, Sf = face_geom(ids)
        add_face(owner[fi], fc, Sf, 1.0)
        if fi < len(neighbour) and neighbour[fi] >= 0:
            add_face(neighbour[fi], fc, Sf, -1.0)

    out_c = []
    out_v = []
    for i in range(n_cells):
        if wsum[i] > 0:
            out_c.append((acc[i][0] / wsum[i], acc[i][1] / wsum[i], acc[i][2] / wsum[i]))
        else:
            out_c.append((0.0, 0.0, 0.0))
        out_v.append(abs(vols[i]))
    return out_c, out_v


def read_boundary(mesh: Path) -> Dict[str, dict]:
    text = read_foam_tokens(mesh / "boundary")
    patches = {}
    for m in re.finditer(
        r"(\w+)\s*\{([^}]+)\}",
        text,
        flags=re.S,
    ):
        name = m.group(1)
        body = m.group(2)
        n_m = re.search(r"nFaces\s+(\d+)", body)
        s_m = re.search(r"startFace\s+(\d+)", body)
        t_m = re.search(r"type\s+(\w+)", body)
        if n_m and s_m:
            patches[name] = {
                "type": t_m.group(1) if t_m else "",
                "nFaces": int(n_m.group(1)),
                "startFace": int(s_m.group(1)),
            }
    return patches


def load_mesh(case: Path):
    mesh = case / "constant" / "polyMesh"
    points = read_points(mesh)
    faces = read_faces(mesh)
    owner = read_label_list(mesh / "owner")
    neighbour = read_label_list(mesh / "neighbour")
    centres, vols = cell_centres_and_volumes(points, faces, owner, neighbour)
    zones = read_cell_zones(mesh)
    boundary = read_boundary(mesh)
    return {
        "points": points,
        "faces": faces,
        "owner": owner,
        "neighbour": neighbour,
        "centres": centres,
        "volumes": vols,
        "zones": zones,
        "boundary": boundary,
        "n_cells": len(vols),
    }
