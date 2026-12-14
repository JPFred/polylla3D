# Generates uniform grid meshes of the unit cube (n points per axis) and
# tetrahedralizes them with TetGen (Delaunay of the points, as the notebook
# does for its uniform meshes). Writes them to data/input/.

import subprocess
from pathlib import Path

from generate_quality_meshes import TETGEN_151 as TETGEN   # same TetGen version as the quality meshes

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "input"

# name: points per axis (n**3 points). The name has no dots: TetGen cuts it at the first '.'
GRID = {"27grid": 3}


def grid_mesh(name, n, out=OUT):
    out.mkdir(parents=True, exist_ok=True)
    node = out / f"{name}.node"
    coords = [i / (n - 1) for i in range(n)]
    with open(node, "w") as f:
        f.write(f"{n ** 3} 3 0 0\n")
        points = ((x, y, z) for z in coords for y in coords for x in coords)
        for i, (x, y, z) in enumerate(points):
            f.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
    subprocess.run([str(TETGEN), "-fzennQ", str(node)], check=True, capture_output=True)
    return out / f"{name}.1"


if __name__ == "__main__":
    for name, n in GRID.items():
        base = grid_mesh(name, n)
        with open(f"{base}.ele") as f:
            n_tetras = int(f.readline().split()[0])
        print(f"{base.name}: {n ** 3} points, {n_tetras} tetrahedra")
