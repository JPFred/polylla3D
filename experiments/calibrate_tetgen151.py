# Calibrates the maximum volume (-a) of TetGen 1.5.1 quality meshes so each
# combination of radius-edge ratio and minimum dihedral angle gives about the
# target number of points, then regenerates each calibrated mesh and records
# its real size, tetrahedron quality and volume range. Writes
# results/tetgen151_calibration.json, read by the experiment scripts.

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from generate_quality_meshes import calibrate_volume, quality_mesh  # noqa: E402
from compare_tetgen_versions import read_mesh, tetra_quality  # noqa: E402

OUT = ROOT / "data" / "experiments" / "tetgen151"
RESULTS = ROOT / "experiments" / "results" / "tetgen151_calibration.json"

TARGETS = [1000, 5000, 10000]
RATIOS = [1.5, 2.0]
ANGLES = [None, 10, 20]


def mesh_name(target, q, ang):     # no dots: TetGen cuts the name at the first '.'
    return f"{target}q{str(q).replace('.', '')}d{ang or 0}"


if __name__ == "__main__":
    results = []
    for target in TARGETS:
        for q in RATIOS:
            for ang in ANGLES:
                a, n = calibrate_volume(target, q, ang, OUT)
                name = mesh_name(target, q, ang)
                pts, tets = read_mesh(quality_mesh(name, a, OUT, q, ang))
                results.append(dict(malla=name, tetgen="1.5.1", puntos_objetivo=target, q=q, angulo=ang, a=a,
                                    puntos=len(pts), tetraedros=len(tets),
                                    **tetra_quality(pts, tets, q, ang or 0)))
                r = results[-1]
                print(f"{name}: a={a:.3e} puntos={r['puntos']} vol=[{r['vol_min']:.2e}, {r['vol_max']:.2e}] "
                      f"diedro_min={r['diedro_min']:.1f}", flush=True)
                with open(RESULTS, "w", encoding="utf-8") as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
