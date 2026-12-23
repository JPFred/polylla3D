# Input meshes of the experiments: generation of quality, grid and random meshes
# of the unit cube with TetGen, reading of TetGen files, tetrahedron quality, and
# the catalog of the definitive meshes (experiments/meshes.json, written by
# notebooks/mesh_generation.ipynb together with the files in data/input/).

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TETGEN = ROOT / "tetgen" / "build" / "tetgen.exe"           # TetGen 1.6
TETGEN_151 = ROOT / "tetgen151" / "build" / "tetgen.exe"    # TetGen 1.5.1, used for the experiments
TETGEN_HSI = ROOT / "tetgen151_2" / "build" / "tetgen.exe"  # development version from Hang Si (1.5.2 / 1.6)

DATA = ROOT / "data"
GENERATED, INPUT, OUTPUT, TEMPORARY = (DATA / d for d in ("generated", "input", "output", "temporary"))
CATALOG = ROOT / "experiments" / "meshes.json"

CUBE_VERTICES = [(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
                 (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)]
CUBE_FACES = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]


# ---------------------------------------------------------------- generation

# Name of a quality mesh, e.g. 5000quality_q20d20 (q = 2.0, minimum dihedral
# angle 20). No dots: TetGen cuts the name at the first '.'
def quality_name(target, ratio, angle):
    return f"{target}quality_q{int(ratio * 10)}d{angle or 0}"


def write_cube_poly(path):
    with open(path, "w") as f:
        f.write("8 3 0 0\n")
        for i, (x, y, z) in enumerate(CUBE_VERTICES):
            f.write(f"{i} {x} {y} {z}\n")
        f.write("6 0\n")
        for quad in CUBE_FACES:
            f.write("1\n4 " + " ".join(map(str, quad)) + "\n")
        f.write("0\n0\n")


# Quality mesh of the unit cube (-pq: maximum radius-edge ratio and optional
# minimum dihedral angle, -a: maximum tetrahedron volume). angle None keeps
# TetGen's default. timeout (seconds) stops TetGen if it does not finish, as can
# happen with strict bounds. Default TetGen 1.5.1: unlike 1.6 it meets the
# dihedral angle bound in every tetrahedron. Returns the path without extension.
def quality_mesh(name, vol, out=GENERATED, ratio=2.0, angle=None, timeout=None, tetgen=TETGEN_151):
    out.mkdir(parents=True, exist_ok=True)
    poly = out / f"{name}.poly"
    write_cube_poly(poly)
    q = f"{ratio}" if angle is None else f"{ratio}/{angle}"
    subprocess.run([str(tetgen), f"-pq{q}a{vol:.10f}fzennQ", str(poly)],
                   check=True, capture_output=True, timeout=timeout)
    return out / f"{name}.1"


# Uniform grid of the unit cube with n points per axis, tetrahedralized by
# TetGen (Delaunay of the points). Returns the path without extension.
def grid_mesh(name, n, out=GENERATED, tetgen=TETGEN_151):
    out.mkdir(parents=True, exist_ok=True)
    node = out / f"{name}.node"
    coords = [i / (n - 1) for i in range(n)]
    with open(node, "w") as f:
        f.write(f"{n ** 3} 3 0 0\n")
        points = ((x, y, z) for z in coords for y in coords for x in coords)
        for i, (x, y, z) in enumerate(points):
            f.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
    subprocess.run([str(tetgen), "-fzennQ", str(node)], check=True, capture_output=True)
    return out / f"{name}.1"


# Delaunay tetrahedralization of n points of the unit cube: its 8 corners plus
# n - 8 uniformly random points (fixed seed, so it is reproducible). TetGen adds
# no points, so the mesh keeps the slivers of a random point set: the
# bad-quality reference (TetGen's refinement -q/-a always gives good
# tetrahedra, even with -q4). Returns the path without extension.
def random_mesh(name, n, seed=0, out=GENERATED, tetgen=TETGEN_151):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    points = np.vstack([np.array(CUBE_VERTICES, dtype=float), rng.random((n - 8, 3))])
    node = out / f"{name}.node"
    with open(node, "w") as f:
        f.write(f"{n} 3 0 0\n")
        for i, (x, y, z) in enumerate(points):
            f.write(f"{i} {x:.17g} {y:.17g} {z:.17g}\n")
    subprocess.run([str(tetgen), "-fzennQ", str(node)], check=True, capture_output=True)
    return out / f"{name}.1"


def n_points(base):
    with open(f"{base}.node") as f:
        return int(f.readline().split()[0])


# Maximum volume (-a) that gives about `target` points, by bisection on log(a):
# the number of points decreases as a grows. Stops when the error is at most tol
# (relative) or after max_iter meshes; returns the best (a, points). With a
# dihedral angle bound the number of points can jump, so the best may miss tol.
def calibrate_volume(target, ratio=2.0, angle=None, out=TEMPORARY, tol=0.05, max_iter=20, tetgen=TETGEN_151):
    lo, hi = 0.38 / target / 50, 0.38 / target * 50      # 0.38/target: the 1.6 rule (0.00038 for 1000)
    best = None
    for _ in range(max_iter):
        a = (lo * hi) ** 0.5
        n = n_points(quality_mesh("calib", a, out, ratio, angle, tetgen=tetgen))
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (a, n)
        if abs(n - target) <= tol * target:
            break
        lo, hi = (a, hi) if n > target else (lo, a)
    return best


# TetGen writes name.1.* next to its input; moves them from src to data/input/
def move_to_input(name, src=GENERATED):
    INPUT.mkdir(parents=True, exist_ok=True)
    for f in src.glob(f"{name}.1.*"):
        shutil.move(str(f), INPUT / f.name)
    return INPUT / f"{name}.1"


# ------------------------------------------------------------------- quality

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
        dihedral_min=float(min_dihedral.min()), dihedral_p1=float(np.percentile(min_dihedral, 1)),
        dihedral_p5=float(np.percentile(min_dihedral, 5)), dihedral_median=float(np.median(min_dihedral)),
        dihedral_ok_pct=float(100 * np.mean(min_dihedral >= angle_bound)),
        radius_edge_p99=float(np.percentile(ratio, 99)), radius_edge_max=float(ratio.max()),
        radius_edge_ok_pct=float(100 * np.mean(ratio <= ratio_bound)),
        volume_min=float(volume.min()), volume_max=float(volume.max()),
    )


# ------------------------------------------------------------------- catalog

# Generation parameters stored with the results of each experiment
PARAMS = ("tetgen", "target_points", "q", "angle", "a", "points_per_axis", "seed")


# Catalog entries whose fields equal the given values,
# e.g. catalog(type="quality", q=2.0, angle=None)
def catalog(**filters):
    with open(CATALOG, encoding="utf-8") as f:
        entries = json.load(f)
    return [m for m in entries if all(m.get(k) == v for k, v in filters.items())]


# Path without extension of the TetGen files of a catalog entry in data/input/
def input_path(entry):
    base = INPUT / f"{entry['mesh']}.1"
    missing = [ext for ext in ("node", "face", "ele", "edge") if not Path(f"{base}.{ext}").exists()]
    if missing:
        raise FileNotFoundError(f"{base}: missing {missing}; run notebooks/mesh_generation.ipynb")
    return base


def params(entry):
    return {k: entry[k] for k in PARAMS if k in entry}
