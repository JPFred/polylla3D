# Exports meshes of the catalog (experiments/meshes.json) to VISF for a visual
# check in Camaron: each tetrahedron is written as a polyhedron with its own 4
# faces, oriented outwards, since Camaron assigns each polygon to a single
# polyhedron. Reads the TetGen files from data/input/ and writes
# <mesh>_camaron.visf to data/output/. Pass mesh names to export only those;
# by default exports the 5000 point quality meshes.

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from meshes import OUTPUT, catalog, input_path, read_mesh  # noqa: E402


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
    names = sys.argv[1:] or [m["mesh"] for m in catalog(type="quality", target_points=5000)]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        entry = catalog(mesh=name)
        if not entry:
            sys.exit(f"{name} is not in experiments/meshes.json")
        pts, tets = read_mesh(input_path(entry[0]))
        write_visf(pts, tets, OUTPUT / f"{name}_camaron.visf")
        print(f"{name}: {len(tets)} tetrahedra -> data/output/{name}_camaron.visf")
