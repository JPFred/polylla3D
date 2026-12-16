# Calibrates the maximum volume (-a) of TetGen 1.5.1 quality meshes so each
# combination of radius-edge ratio and minimum dihedral angle gives about the
# target number of points, then regenerates each calibrated mesh and records
# its real size, tetrahedron quality and volume range. Writes
# results/tetgen151_calibration.json, whose volumes notebooks/mesh_generation.ipynb
# reuses to avoid calibrating again.

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
from meshes import TEMPORARY, calibrate_volume, quality_mesh, quality_name, read_mesh, tetra_quality  # noqa: E402

OUT = TEMPORARY / "tetgen151_calibration"
RESULTS = ROOT / "experiments" / "results" / "tetgen151_calibration.json"

TARGETS = [1000, 5000, 10000]
RATIOS = [1.5, 2.0]
ANGLES = [None, 10, 20]


if __name__ == "__main__":
    results = []
    for target in TARGETS:
        for q in RATIOS:
            for ang in ANGLES:
                a, n = calibrate_volume(target, q, ang, OUT)
                name = quality_name(target, q, ang)
                pts, tets = read_mesh(quality_mesh(name, a, OUT, q, ang))
                results.append(dict(mesh=name, tetgen="1.5.1", target_points=target, q=q, angle=ang, a=a,
                                    points=len(pts), tetrahedra=len(tets),
                                    **tetra_quality(pts, tets, q, ang or 0)))
                r = results[-1]
                print(f"{name}: a={a:.3e} points={r['points']} vol=[{r['volume_min']:.2e}, {r['volume_max']:.2e}] "
                      f"dihedral_min={r['dihedral_min']:.1f}", flush=True)
                with open(RESULTS, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
