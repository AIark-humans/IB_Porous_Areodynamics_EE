from __future__ import annotations

import csv
import json
import math
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts.paths import RESULTS, RUNS, aoa_list, case_dir, material_list
from scripts.porous_force import porous_coeffs


def _find_coeff_file(case: Path) -> Optional[Path]:
    hits = list(case.glob("postProcessing/**/coefficient*.dat"))
    hits += list(case.glob("postProcessing/**/forceCoeffs*.dat"))
    if not hits:
        return None
    hits.sort(key=lambda p: p.stat().st_mtime)
    return hits[-1]


def _parse_header_columns(lines: List[str]) -> Optional[List[str]]:
    header = None
    for line in lines:
        if not line.startswith("#"):
            break
        header = line
    if not header:
        return None
    raw = header.lstrip("#").strip()
    return re.split(r"\s+", raw)


def _col(names: List[str], *candidates: str) -> Optional[int]:
    lower = [n.lower() for n in names]
    for cand in candidates:
        if cand.lower() in lower:
            return lower.index(cand.lower())
    return None


def parse_force_coeffs(path: Path, last_frac: float = 0.1) -> Optional[dict]:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    cols = _parse_header_columns(lines)
    data = []
    for line in lines:
        if not line.strip() or line.startswith("#"):
            continue
        vals = [float(x) for x in line.split()]
        data.append(vals)
    if not data:
        return None
    # Drop Inf/NaN or |Cd| > 8 (diverged SIMPLE).
    if cols and len(cols) >= 2:
        i_cd_pre = _col(cols, "Cd", "cd")
    else:
        i_cd_pre = 1
    cleaned = []
    for row in data:
        if i_cd_pre is None or i_cd_pre >= len(row):
            cleaned.append(row)
            continue
        cd_v = row[i_cd_pre]
        if cd_v != cd_v or abs(cd_v) > 8.0:
            continue
        cleaned.append(row)
    data = cleaned or data
    n_avg = max(1, int(math.ceil(len(data) * last_frac)))
    chunk = data[-n_avg:]
    n = len(chunk[0])

    def mean(idx: Optional[int]) -> Optional[float]:
        if idx is None or idx >= n:
            return None
        return sum(row[idx] for row in chunk) / len(chunk)

    if cols and len(cols) >= 2:
        i_cd = _col(cols, "Cd", "cd")
        i_cl = _col(cols, "Cl", "cl")
        i_cm = _col(cols, "CmPitch", "Cm", "cmPitch", "cm")
        i_t = _col(cols, "Time", "time")
    else:
        i_t, i_cd, i_cl, i_cm = 0, 1, 3, 4  # Time Cd Ss Cl ...
        if n == 7:
            i_cd, i_cl, i_cm = 1, 3, 5
    cd = mean(i_cd)
    cl = mean(i_cl)
    if cd is None or cl is None:
        return None
    return {
        "Cd_wall": cd,
        "Cl_wall": cl,
        "Cm_wall": mean(i_cm),
        "n_samples": len(chunk),
        "last_time": mean(i_t),
        "coeff_file": str(path),
    }


def material_label(phi: Optional[float]) -> str:
    return "solid" if phi is None else f"{phi:.2f}"


def collect_rows(quick: bool = False) -> List[dict]:
    rows = []
    for phi in material_list():
        for aoa in aoa_list(quick=quick):
            case = case_dir(phi, aoa)
            if not case.is_dir():
                continue
            rec: Dict = {
                "material": material_label(phi),
                "phi": "" if phi is None else f"{phi:.4f}",
                "aoa_deg": aoa,
                "case": case.name,
                "complete": (case / "COMPLETED.json").is_file(),
            }
            coeff_file = _find_coeff_file(case)
            if coeff_file:
                parsed = parse_force_coeffs(coeff_file)
                if parsed:
                    rec.update(parsed)
            try:
                extra = porous_coeffs(case, aoa)
            except Exception as exc:
                extra = None
                rec["porous_error"] = str(exc)
            if extra:
                rec["Cl_porous"] = extra["Cl_porous"]
                rec["Cd_porous"] = extra["Cd_porous"]
                rec["Cl"] = rec.get("Cl_wall", 0.0) + extra["Cl_porous"]
                rec["Cd"] = rec.get("Cd_wall", 0.0) + extra["Cd_porous"]
            else:
                rec["Cl_porous"] = 0.0
                rec["Cd_porous"] = 0.0
                rec["Cl"] = rec.get("Cl_wall")
                rec["Cd"] = rec.get("Cd_wall")
            cl, cd = rec.get("Cl"), rec.get("Cd")
            if cl is not None and cd not in (None, 0):
                rec["Cl_Cd"] = cl / cd
            else:
                rec["Cl_Cd"] = ""
            rows.append(rec)
    return rows


def write_csv(path: Path, rows: List[dict]) -> None:
    if not rows:
        print("No cases found under runs/. Nothing to write.")
        return
    keys = [
        "material",
        "phi",
        "aoa_deg",
        "Cl",
        "Cd",
        "Cl_Cd",
        "Cl_wall",
        "Cd_wall",
        "Cl_porous",
        "Cd_porous",
        "Cm_wall",
        "complete",
        "n_samples",
        "last_time",
        "case",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"Wrote {path}  ({len(rows)} rows)")


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Also run scripts/visualize.py",
    )
    args = parser.parse_args(argv)
    rows = collect_rows(quick=args.quick)
    write_csv(RESULTS / "polars.csv", rows)
    if args.plot:
        from scripts.visualize import main as viz_main

        return viz_main([])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
