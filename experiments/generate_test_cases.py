# Generates small controlled test cases (tetrahedralizations with a known
# expected result). Each case is written as .node/.ele to data/generated/ and
# completed by TetGen (-r) with .face and .edge, in the same format as the
# other input meshes; TetGen's output is moved to data/input/.

import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
from meshes import GENERATED, TETGEN_151, move_to_input  # noqa: E402


# Writes name.node and name.ele (0-indexed, positively oriented tetrahedra),
# runs TetGen to reconstruct the mesh into name.1.* and moves it to data/input/
def write_case(name, pts, tets, out=GENERATED):
    out.mkdir(parents=True, exist_ok=True)
    P = np.array(pts, dtype=float)
    oriented = []
    for t in tets:
        t = list(t)
        a, b, c, d = P[t]
        if np.dot(np.cross(b - a, c - a), d - a) < 0:
            t[2], t[3] = t[3], t[2]
        oriented.append(t)
    with open(out / f"{name}.node", "w") as f:
        f.write(f"{len(P)} 3 0 0\n")
        for i, (x, y, z) in enumerate(P):
            f.write(f"{i} {x:.6f} {y:.6f} {z:.6f}\n")
    with open(out / f"{name}.ele", "w") as f:
        f.write(f"{len(oriented)} 4 0\n")
        for i, t in enumerate(oriented):
            f.write(f"{i} {' '.join(map(str, t))}\n")
    subprocess.run([str(TETGEN_151), "-rfeennzQ", str(out / name)], check=True)
    return move_to_input(name, out)


# Hexagonal bipyramid: 6 tetrahedra around the axis pq (p = 0, q = 1,
# equator r1..r6 = 2..7). The equator radii grow, so each tetrahedron selects
# its next radial face and (p, q, r1) is selected by none: Face builds one
# polyhedron with the barrier face (p, q, r1), whose tip is pq. Expected
# result after repair: 2 polyhedra of 3 tetrahedra, split by (p, q, r4).
# Checked with the are1 and area criteria.
def bipyramid(radii=(0.60, 0.68, 0.76, 0.84, 0.92, 1.00)):
    pts = [(0, 0, 1), (0, 0, -1)]
    for i, rho in enumerate(radii):
        a = math.radians(60 * i)
        pts.append((rho * math.cos(a), rho * math.sin(a), 0))
    tets = [(0, 1, 2 + i, 2 + (i + 1) % 6) for i in range(6)]
    return write_case("bipyramid", pts, tets)


if __name__ == "__main__":
    print(bipyramid())
