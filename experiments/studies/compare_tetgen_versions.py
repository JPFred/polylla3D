# Compares TetGen 1.6 (tetgen/), 1.5.1 (tetgen151/) and a development version
# from Hang Si (tetgen151_2/) on the same quality parameters: whether TetGen
# finishes, the mesh size and the real quality of the tetrahedra (minimum
# dihedral angle and radius-edge ratio distributions, volume range).
# Edit VERSIONS, VOLUMES, RATIOS and ANGLES to run a smaller comparison.

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from meshes import TEMPORARY, TETGEN, TETGEN_151, TETGEN_HSI, quality_mesh, read_mesh, tetra_quality  # noqa: E402

OUT = TEMPORARY / "tetgen_versions"
RESULTS = ROOT / "experiments" / "results" / "tetgen_versions.json"

VERSIONS = {"1.6": TETGEN, "1.5.1": TETGEN_151, "hangsi": TETGEN_HSI}
# target points -> maximum tetrahedron volume (-a), the TetGen 1.6 values of Alvarez's notebook
VOLUMES = {"1000": 0.00038, "5000": 0.0000695, "10000": 0.000033}
RATIOS = [1.5, 2.0]               # maximum radius-edge ratio (-q)
ANGLES = [None, 10, 20]           # minimum dihedral angle in degrees (None: TetGen's default); 25 and 30 never finish
TIMEOUT = 120                     # seconds; strict angles can keep TetGen running for a long time


def run(version, exe, size, vol, q, ang):
    name = f"v{version.replace('.', '')}_{size}quality_q{int(q * 10)}d{ang or 0}"   # no dots
    row = dict(version=version, mesh=name, target_points=int(size), a=vol, q=q, angle=ang)
    t0 = time.perf_counter()
    try:
        base = quality_mesh(name, vol, OUT, ratio=q, angle=ang, timeout=TIMEOUT, tetgen=exe)
        row["time_s"] = time.perf_counter() - t0
        pts, tets = read_mesh(base)
        row.update(finished=True, points=len(pts), tetrahedra=len(tets),
                   **tetra_quality(pts, tets, q, ang if ang is not None else 0))
    except subprocess.TimeoutExpired:
        row.update(finished=False, time_s=TIMEOUT)
    except subprocess.CalledProcessError as e:
        row.update(finished=False, error=e.stderr.decode(errors="replace")[-300:])
    return row


def report(results):
    print(f"\n{'version':<8}{'target':>7}{'q':>5}{'ang':>5}{'points':>8}{'tets':>8}{'t(s)':>7}"
          f"{'d.min':>7}{'d.p1':>7}{'d.p5':>7}{'d.med':>7}{'d.ok%':>7}{'re.p99':>8}{'re.ok%':>8}"
          f"{'v.min':>10}{'v.max/a':>9}")
    for r in results:
        head = f"{r['version']:<8}{r['target_points']:>7}{r['q']:>5}{str(r['angle'] or '-'):>5}"
        if not r["finished"]:
            print(head + f"   did not finish in {TIMEOUT} s")
            continue
        print(head + f"{r['points']:>8}{r['tetrahedra']:>8}{r['time_s']:>7.1f}{r['dihedral_min']:>7.2f}"
              f"{r['dihedral_p1']:>7.2f}{r['dihedral_p5']:>7.2f}{r['dihedral_median']:>7.2f}"
              f"{r['dihedral_ok_pct']:>7.2f}{r['radius_edge_p99']:>8.3f}{r['radius_edge_ok_pct']:>8.2f}"
              f"{r['volume_min']:>10.2e}{r['volume_max'] / r['a']:>9.2f}")


if __name__ == "__main__":
    results = []
    for version, exe in VERSIONS.items():
        for size, vol in VOLUMES.items():
            for q in RATIOS:
                for ang in ANGLES:
                    results.append(run(version, exe, size, vol, q, ang))
                    print(results[-1]["mesh"], "ok" if results[-1]["finished"] else "DID NOT FINISH", flush=True)
                    with open(RESULTS, "w", encoding="utf-8") as f:   # saved after each mesh
                        json.dump(results, f, ensure_ascii=False, indent=2)
    report(results)
