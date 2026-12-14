# Compares TetGen 1.6 (tetgen/) and 1.5.1 (tetgen151/) on the same quality
# parameters: whether TetGen finishes, the mesh size and the real quality of
# the tetrahedra (minimum dihedral angle and radius-edge ratio distributions).
# Edit VERSIONS, VOLUMES, RATIOS and ANGLES to run a smaller comparison.

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from generate_quality_meshes import TETGEN, TETGEN_151, TETGEN_HSI, quality_mesh  # noqa: E402

# Generated meshes go to data/experiments/ (ignored by git)
OUT = ROOT / "data" / "experiments" / "tetgen_versions"
RESULTS = ROOT / "experiments" / "results" / "tetgen_versions.json"

VERSIONS = {"1.6": TETGEN, "1.5.1": TETGEN_151, "hangsi": TETGEN_HSI}
# name -> maximum tetrahedron volume (-a), same values as final_experiments.py
VOLUMES = {"1000": 0.00038, "5000": 0.0000695, "10000": 0.000033}
RATIOS = [1.5, 2.0]               # maximum radius-edge ratio (-q)
ANGLES = [None, 10, 20]           # minimum dihedral angle in degrees (None: TetGen's default); 25 and 30 never finish
TIMEOUT = 120                     # seconds; strict angles can keep TetGen running for a long time


def read_mesh(base):
    with open(f"{base}.node") as f:
        n = int(f.readline().split()[0])
        pts = np.array([[float(x) for x in f.readline().split()[1:4]] for _ in range(n)])
    with open(f"{base}.ele") as f:
        m = int(f.readline().split()[0])
        tets = np.array([[int(x) for x in f.readline().split()[1:5]] for _ in range(m)])
    return pts, tets


# Minimum dihedral angle and radius-edge ratio (circumradius / shortest edge)
# of every tetrahedron, summarized as percentiles and share meeting each bound
def tetra_quality(pts, tets, ratio_bound, angle_bound):
    P = pts[tets]
    a, b, c, d = P[:, 0], P[:, 1], P[:, 2], P[:, 3]
    dihedrals = []
    for i, j, k, l in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)]:
        e = P[:, j] - P[:, i]
        n1 = np.cross(e, P[:, k] - P[:, i])
        n2 = np.cross(e, P[:, l] - P[:, i])
        cos = np.einsum("ij,ij->i", n1, n2) / (np.linalg.norm(n1, axis=1) * np.linalg.norm(n2, axis=1))
        dihedrals.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    min_dihedral = np.min(dihedrals, axis=0)
    A = 2 * np.stack([b - a, c - a, d - a], axis=1)
    rhs = np.stack([np.sum(b * b - a * a, 1), np.sum(c * c - a * a, 1), np.sum(d * d - a * a, 1)], axis=1)
    center = np.linalg.solve(A, rhs[..., None])[..., 0]
    R = np.linalg.norm(center - a, axis=1)
    edges = [np.linalg.norm(P[:, j] - P[:, i], axis=1) for i in range(4) for j in range(i + 1, 4)]
    ratio = R / np.min(edges, axis=0)
    volume = np.abs(np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a))) / 6
    return dict(
        diedro_min=float(min_dihedral.min()), diedro_p1=float(np.percentile(min_dihedral, 1)),
        diedro_p5=float(np.percentile(min_dihedral, 5)), diedro_mediana=float(np.median(min_dihedral)),
        diedro_cumple_pct=float(100 * np.mean(min_dihedral >= angle_bound)),
        radio_arista_p99=float(np.percentile(ratio, 99)), radio_arista_max=float(ratio.max()),
        radio_arista_cumple_pct=float(100 * np.mean(ratio <= ratio_bound)),
        vol_min=float(volume.min()), vol_max=float(volume.max()),
    )


def run(version, exe, size, vol, q, ang):
    name = f"v{version.replace('.', '')}_{size}q{str(q).replace('.', '')}d{ang or 0}"   # no dots
    row = dict(version=version, malla=name, puntos_objetivo=size, a=vol, q=q, angulo=ang)
    t0 = time.perf_counter()
    try:
        base = quality_mesh(name, vol, OUT, ratio=q, angle=ang, timeout=TIMEOUT, tetgen=exe)
        row["tiempo_s"] = time.perf_counter() - t0
        pts, tets = read_mesh(base)
        row.update(termino=True, puntos=len(pts), tetraedros=len(tets),
                   **tetra_quality(pts, tets, q, ang if ang is not None else 0))
    except subprocess.TimeoutExpired:
        row.update(termino=False, tiempo_s=TIMEOUT)
    except subprocess.CalledProcessError as e:
        row.update(termino=False, error=e.stderr.decode(errors="replace")[-300:])
    return row


def report(results):
    print(f"\n{'version':<8}{'objet.':>7}{'q':>5}{'ang':>5}{'puntos':>8}{'tets':>8}{'t(s)':>7}"
          f"{'d.min':>7}{'d.p1':>7}{'d.p5':>7}{'d.med':>7}{'d.ok%':>7}{'re.p99':>8}{'re.ok%':>8}"
          f"{'v.min':>10}{'v.max/a':>9}")
    for r in results:
        head = f"{r['version']:<8}{r['puntos_objetivo']:>7}{r['q']:>5}{str(r['angulo'] or '-'):>5}"
        if not r["termino"]:
            print(head + f"   no terminó en {TIMEOUT} s")
            continue
        print(head + f"{r['puntos']:>8}{r['tetraedros']:>8}{r['tiempo_s']:>7.1f}{r['diedro_min']:>7.2f}"
              f"{r['diedro_p1']:>7.2f}{r['diedro_p5']:>7.2f}{r['diedro_mediana']:>7.2f}"
              f"{r['diedro_cumple_pct']:>7.2f}{r['radio_arista_p99']:>8.3f}{r['radio_arista_cumple_pct']:>8.2f}"
              f"{r['vol_min']:>10.2e}{r['vol_max'] / r['a']:>9.2f}")


if __name__ == "__main__":
    results = []
    for version, exe in VERSIONS.items():
        for size, vol in VOLUMES.items():
            for q in RATIOS:
                for ang in ANGLES:
                    results.append(run(version, exe, size, vol, q, ang))
                    print(results[-1]["malla"], "ok" if results[-1]["termino"] else "NO TERMINO", flush=True)
                    with open(RESULTS, "w", encoding="utf-8") as f:   # saved after each mesh
                        json.dump(results, f, ensure_ascii=False, indent=2)
    report(results)
