# Generates quality meshes of the unit cube with TetGen (-pq: maximum
# radius-edge ratio and optional minimum dihedral angle, -a: maximum
# tetrahedron volume) and writes them to data/input/.

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TETGEN = ROOT / "tetgen" / "build" / "tetgen.exe"          # TetGen 1.6
TETGEN_151 = ROOT / "tetgen151" / "build" / "tetgen.exe"   # TetGen 1.5.1
TETGEN_HSI = ROOT / "tetgen151_2" / "build" / "tetgen.exe" # development version from Hang Si (1.5.2 / 1.6)
OUT = ROOT / "data" / "input"

# name: maximum tetrahedron volume (-a). The name has no dots: TetGen cuts it at the first '.'
QUALITY = {"43quality": 0.02}

CUBE_VERTICES = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                 (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
CUBE_FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]


def write_cube_poly(path):
    with open(path, "w") as f:
        f.write("8 3 0 0\n")
        for i, (x, y, z) in enumerate(CUBE_VERTICES):
            f.write(f"{i} {x} {y} {z}\n")
        f.write("6 0\n")
        for quad in CUBE_FACES:
            f.write("1\n4 " + " ".join(map(str, quad)) + "\n")
        f.write("0\n0\n")


# ratio: maximum radius-edge ratio (TetGen default 2.0); angle: minimum
# dihedral angle in degrees, or None for TetGen's default. timeout (seconds)
# stops TetGen if it does not finish, as can happen with strict bounds.
# tetgen: executable to use. Default 1.5.1, the version chosen for the
# experiments: unlike 1.6 it meets the dihedral angle bound in every tetrahedron.
def quality_mesh(name, vol, out=OUT, ratio=2.0, angle=None, timeout=None, tetgen=TETGEN_151):
    out.mkdir(parents=True, exist_ok=True)
    poly = out / f"{name}.poly"
    write_cube_poly(poly)
    q = f"{ratio}" if angle is None else f"{ratio}/{angle}"
    subprocess.run([str(tetgen), f"-pq{q}a{vol:.10f}fzennQ", str(poly)],
                   check=True, capture_output=True, timeout=timeout)
    return out / f"{name}.1"


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, vol in QUALITY.items():
        base = quality_mesh(name, vol)
        with open(f"{base}.node") as f:
            n_points = int(f.readline().split()[0])
        print(f"{base.name}: {n_points} points (a = {vol})")
