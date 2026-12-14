# Exports the calibrated TetGen 1.5.1 meshes (calibrate_tetgen151.py) to VISF
# for a visual check in Camaron: each tetrahedron is written as a polyhedron
# with its own 4 faces, oriented outwards, since Camaron assigns each polygon
# to a single polyhedron. Writes <mesh>_camaron.visf next to each mesh in
# data/experiments/tetgen151/. Pass mesh names to export only those.

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from calibrate_tetgen151 import OUT, mesh_name, RATIOS, ANGLES  # noqa: E402
from compare_tetgen_versions import read_mesh  # noqa: E402


def write_visf(pts, tets, filename):
    pts = (pts - pts.mean(axis=0)) * 100            # centered and scaled, as printVISF_camaron
    a, b, c, d = (pts[tets[:, i]] for i in range(4))
    positive = np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) > 0
    with open(filename, "w") as fh:
        fh.write("2 2\n%d\n" % len(pts))
        for x, y, z in pts:
            fh.write("%f %f %f\n" % (x, y, z))
        fh.write("%d\n" % (4 * len(tets)))
        for (v0, v1, v2, v3), pos in zip(tets, positive):
            faces = [(v1, v2, v3), (v0, v3, v2), (v0, v1, v3), (v0, v2, v1)]   # outwards if positive
            for f in faces:
                fh.write("3 %d %d %d\n" % (f if pos else (f[0], f[2], f[1])))
        fh.write("%d\n" % len(tets))
        for t in range(len(tets)):
            fh.write("4 %d %d %d %d\n" % tuple(range(4 * t, 4 * t + 4)))


if __name__ == "__main__":
    names = sys.argv[1:] or [mesh_name(5000, q, ang) for q in RATIOS for ang in ANGLES]
    for name in names:
        pts, tets = read_mesh(OUT / f"{name}.1")
        write_visf(pts, tets, OUT / f"{name}_camaron.visf")
        print(f"{name}: {len(tets)} tetraedros -> {name}_camaron.visf")
