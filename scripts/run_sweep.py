from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from scripts.make_mesh import write_mesh_case
from scripts.paths import (
    MESH_CASE,
    RESULTS,
    RUNS,
    aoa_list,
    aoa_to_velocity,
    case_dir,
    material_list,
)
from scripts.permeability import conversion_rows, format_table, write_csv
from scripts.write_case import write_case

DONE_NAME = "COMPLETED.json"


FOAM_CMDS = ("blockMesh", "foamRun")


def which_foam() -> None:
    missing = [cmd for cmd in FOAM_CMDS if shutil.which(cmd) is None]
    if missing:
        raise SystemExit(
            "OpenFOAM commands not on PATH: "
            + ", ".join(missing)
            + "\nOpen the blueCFD-Core 2024 terminal, then:\n"
            "  cd /c/Users/kumar_sinmxcz/IB_EE\n"
            "  python scripts/run_sweep.py\n"
            "Install path must contain no spaces (e.g. C:\\blueCFD-Core\\2024)."
        )


def run_cmd(args, cwd: Path, log_name: str) -> int:
    log_path = cwd / log_name
    print(f"  $ {' '.join(args)}   (cwd={cwd})")
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"# {' '.join(args)}\n")
        log.flush()
        proc = subprocess.run(
            args,
            cwd=str(cwd),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )
    return proc.returncode


MESH_STAMP = MESH_CASE / "MESH_OK.json"


def mesh_stamp_payload() -> dict:
    return {
        "n_cells_expected": (
            2 * config.N_CHORD * config.N_COATING
            + 2 * config.N_CHORD * config.N_NORMAL_OUTER
            + 2 * config.N_WAKE * config.N_COATING
            + 2 * config.N_WAKE * config.N_NORMAL_OUTER
            + config.N_WAKE
        ),
        "coating": config.COATING_THICKNESS_CHORD,
        "n_chord": config.N_CHORD,
        "version": 2,
    }


def polymesh_files_ok(mesh_case: Path) -> bool:
    pm = mesh_case / "constant" / "polyMesh"
    required = ("points", "faces", "owner", "neighbour", "boundary")
    for name in required:
        path = pm / name
        if not path.is_file() or path.stat().st_size < 200:
            return False
    return True


def mesh_is_valid(mesh_case: Path) -> bool:
    if not polymesh_files_ok(mesh_case):
        return False
    if not MESH_STAMP.is_file():
        return False
    try:
        got = json.loads(MESH_STAMP.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return got == mesh_stamp_payload()


def build_mesh(force: bool = False) -> None:
    if mesh_is_valid(MESH_CASE) and not force:
        print(f"Using existing mesh at {MESH_CASE}")
        return
    print("Generating C-mesh with blockMesh ...")
    write_mesh_case(MESH_CASE)
    which_foam()
    pm = MESH_CASE / "constant" / "polyMesh"
    if pm.exists() and not polymesh_files_ok(MESH_CASE):
        shutil.rmtree(pm)
    rc = run_cmd(["blockMesh"], MESH_CASE, "log.blockMesh")
    if rc != 0:
        raise SystemExit(f"blockMesh failed. See {MESH_CASE / 'log.blockMesh'}")
    if not polymesh_files_ok(MESH_CASE):
        raise SystemExit(
            f"blockMesh finished but polyMesh is incomplete. See {MESH_CASE / 'log.blockMesh'}"
        )
    if shutil.which("checkMesh"):
        run_cmd(["checkMesh"], MESH_CASE, "log.checkMesh")
        check = (MESH_CASE / "log.checkMesh").read_text(
            encoding="utf-8", errors="replace"
        )
        if "Failed" in check and "Failed 0 mesh checks" not in check:
            raise SystemExit(
                "checkMesh failed (inverted/non-orthogonal cells). "
                f"See {MESH_CASE / 'log.checkMesh'}"
            )
    MESH_STAMP.write_text(
        json.dumps(mesh_stamp_payload(), indent=2),
        encoding="utf-8",
    )
    print("Mesh complete.")


def is_complete(case: Path) -> bool:
    path = case / DONE_NAME
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return bool(payload.get("complete") and payload.get("solved_p"))


def mark_complete(case: Path, extra: dict) -> None:
    payload = {"complete": True, **extra}
    (case / DONE_NAME).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def summarize_fail(log_path: Path) -> str:
    if not log_path.is_file():
        return "(no log)"
    text = log_path.read_text(encoding="utf-8", errors="replace")
    crashed_in_p = "GAMGSolver" in text or "correctPressure" in text
    if "GAMGSolver" in text and (
        "sigFpeHandler" in text or "Floating point exception" in text.lower()
    ):
        hint = "SIGFPE in GAMG pressure solver"
    elif "sigFpeHandler" in text or "Floating point exception" in text.lower():
        hint = "SIGFPE (solution blew up: Inf/NaN)"
    elif "FOAM FATAL" in text:
        hint = "FOAM FATAL ERROR"
    else:
        hint = "exit error"
    if "Solving for p" not in text:
        if crashed_in_p:
            hint += "; crashed during first pressure solve"
        else:
            hint += "; pressure equation never ran"
    lines = [ln for ln in text.splitlines() if ln.strip()]
    tail = " | ".join(lines[-4:])[:240]
    return f"{hint}. last: {tail}"


def pressure_was_solved(log_path: Path) -> bool:
    if not log_path.is_file():
        return False
    text = log_path.read_text(encoding="utf-8", errors="replace")
    return "Solving for p" in text


def latest_time_dir(case: Path) -> Optional[Path]:
    times = []
    for p in case.iterdir():
        if not p.is_dir():
            continue
        try:
            t = float(p.name)
        except ValueError:
            continue
        times.append((t, p))
    if not times:
        return None
    return max(times, key=lambda item: item[0])[1]


def wipe_old_times(case: Path) -> None:
    if not case.is_dir():
        return
    for child in list(case.iterdir()):
        if child.name in {"VTK", "dynamicCode", "postProcessing"} and child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
            continue
        if not child.is_dir():
            continue
        try:
            t = float(child.name)
        except ValueError:
            continue
        if t != 0.0:
            shutil.rmtree(child, ignore_errors=True)


def seed_turbulence(dest: Path, phi, aoa: float) -> None:
    best = None
    best_d = None
    for other in dest.parent.iterdir() if dest.parent.is_dir() else []:
        done = other / DONE_NAME
        if not done.is_file() or other == dest:
            continue
        try:
            info = json.loads((other / "run_info.json").read_text(encoding="utf-8"))
            payload = json.loads(done.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if info.get("phi") != phi:
            continue
        if not payload.get("solved_p"):
            continue
        try:
            other_aoa = float(info["aoa_deg"])
        except (KeyError, TypeError, ValueError):
            continue
        d = abs(other_aoa - aoa)
        if best_d is None or d < best_d:
            best_d = d
            best = other
    if best is None or best_d is None or best_d > 15.0:
        return
    latest = latest_time_dir(best)
    if latest is None or abs(float(latest.name)) < 1e-12:
        return
    copied = []
    for name in ("nuTilda", "nut"):
        src = latest / name
        if src.is_file():
            shutil.copy2(src, dest / "0" / name)
            copied.append(name)
    if copied:
        print(f"  seeded {', '.join(copied)} from {best.name} t={latest.name}")


def mark_failed(case: Path, reason: str) -> None:
    (case / "FAILED.json").write_text(
        json.dumps({"complete": False, "reason": reason}, indent=2),
        encoding="utf-8",
    )


def clear_phi_files(case: Path) -> None:
    # Windows: 0/phi (flux) and Phi (potential) are the same file.
    zero = case / "0"
    if not zero.is_dir():
        return
    for p in list(zero.iterdir()):
        if p.name.lower() in {"phi", "phi.gz", "phi_0", "phi_0.gz"}:
            p.unlink(missing_ok=True)


def last_cd_sane(case: Path, max_abs_cd: float = 8.0) -> bool:
    hits = list(case.glob("postProcessing/**/forceCoeffs.dat"))
    if not hits:
        return True
    hits.sort(key=lambda p: p.stat().st_mtime)
    lines = [
        ln
        for ln in hits[-1].read_text(encoding="utf-8", errors="replace").splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    if not lines:
        return True
    try:
        vals = [float(x) for x in lines[-1].split()]
        cd = vals[1] if len(vals) > 1 else 0.0
    except ValueError:
        return False
    return abs(cd) <= max_abs_cd


def run_one(
    phi, aoa: float, vtk: bool, force: bool = False, mark: bool = True
) -> None:
    case = case_dir(phi, aoa)
    if is_complete(case) and not force:
        print(f"SKIP  {case.name} (already completed)")
        return
    if force and (case / DONE_NAME).is_file():
        (case / DONE_NAME).unlink()
    failed_marker = case / "FAILED.json"
    if failed_marker.is_file():
        failed_marker.unlink()
    wipe_old_times(case)
    ux, uy = aoa_to_velocity(config.U_INF, aoa)
    write_case(phi, aoa, ux, uy)
    seed_turbulence(case, phi, aoa)
    clear_phi_files(case)
    label = "solid" if phi is None else f"phi={phi:.2f}"
    print(f"RUN   {label}  AOA={aoa:+.1f} deg  -> {case.name}")
    t0 = time.time()
    rc = run_cmd(["foamRun"], case, "log.foamRun")
    elapsed = time.time() - t0
    log = case / "log.foamRun"
    if rc != 0:
        reason = summarize_fail(log)
        print(f"FAIL  {case.name}  ({elapsed:.0f}s)  {reason}")
        mark_failed(case, reason)
        return
    if not pressure_was_solved(log):
        reason = "foamRun exited 0 but never solved p (see log.foamRun)"
        print(f"FAIL  {case.name}  {reason}")
        mark_failed(case, reason)
        return
    if not last_cd_sane(case):
        reason = "Cd exploded (|Cd| > 8); SIMPLE drifted after the plateau"
        print(f"FAIL  {case.name}  {reason}")
        mark_failed(case, reason)
        return
    if vtk and shutil.which("foamToVTK"):
        run_cmd(["foamToVTK", "-latestTime"], case, "log.foamToVTK")
    if mark:
        mark_complete(case, {"elapsed_s": elapsed, "returncode": rc, "solved_p": True})
        print(f"DONE  {case.name}  ({elapsed:.0f}s)")
    else:
        print(f"DONE  {case.name}  ({elapsed:.0f}s)  [not marked complete; --end-time test]")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="NACA 0012 surface-porosity OpenFOAM sweep."
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Solid + one porosity at AOA=0 only.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use AOA_QUICK from config.py instead of the full polar.",
    )
    parser.add_argument(
        "--mesh-only",
        action="store_true",
        help="Generate the mesh and stop.",
    )
    parser.add_argument(
        "--rebuild-mesh",
        action="store_true",
        help="Force blockMesh even if a mesh already exists.",
    )
    parser.add_argument(
        "--no-vtk",
        action="store_true",
        help="Do not call foamToVTK after each run.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run cases even if COMPLETED.json exists (needed after solver fixes).",
    )
    parser.add_argument(
        "--end-time",
        type=int,
        default=None,
        help="Override config.END_TIME (SIMPLE iterations) for this sweep.",
    )
    args = parser.parse_args(argv)
    mark_complete_cases = True
    if args.end_time is not None:
        config.END_TIME = args.end_time
        mark_complete_cases = False

    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)

    rows = conversion_rows()
    print(format_table(rows))
    write_csv(RESULTS / "permeability_table.csv", rows)
    print()

    build_mesh(force=args.rebuild_mesh)
    if args.mesh_only:
        return 0

    which_foam()
    materials = material_list(smoke=args.smoke)
    aoas = aoa_list(quick=args.quick, smoke=args.smoke)
    jobs = [(phi, aoa) for phi in materials for aoa in aoas]
    print(f"{len(jobs)} cases  ({len(materials)} materials x {len(aoas)} AOAs)")
    for i, (phi, aoa) in enumerate(jobs, 1):
        print(f"[{i}/{len(jobs)}]")
        run_one(
            phi,
            aoa,
            vtk=not args.no_vtk,
            force=args.force,
            mark=mark_complete_cases,
        )
    print("Sweep finished. Next: python scripts/collect_results.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
