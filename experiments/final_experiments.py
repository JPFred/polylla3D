# Final experiments: Polylla 3D Face (criterion are1, the best one in Alvarez's
# thesis) and Edge (without and with the merge phase of single tetrahedra) on
# every mesh of the catalog (experiments/meshes.json: quality, grid and random meshes),
# with the same metrics for every run. Times are measured separately for
# reading the mesh, building the polyhedral mesh and computing the metrics.
# The polyhedral mesh of each run is exported for Camaron to data/output/final/.

import contextlib
import io
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from newMesh import EdgeTetrahedronMesh, FaceTetrahedronMesh  # noqa: E402
from PolyllaFace import PolyllaFace  # noqa: E402
from PolyllaEdge import PolyllaEdge  # noqa: E402
from merge_criteria import ConvexityCriterion  # noqa: E402
from metrics import convexity_index, edge_ratio, kernel_ratio, polyhedron_faces, solidity  # noqa: E402
from meshes import OUTPUT, catalog, input_path, params  # noqa: E402

RESULTS = ROOT / "experiments" / "results" / "final_experiments.json"
OUT = OUTPUT / "final"     # polyhedral mesh of each run, for Camaron
EPS = 1e-9

# (name, mesh class, builder)
ALGORITHMS = [
    ("face are1", FaceTetrahedronMesh, lambda m: PolyllaFace(m, "are1")),
    ("edge no merge", EdgeTetrahedronMesh, lambda m: PolyllaEdge(m, separate_hanging=True)),
    ("edge convexity", EdgeTetrahedronMesh,
     lambda m: PolyllaEdge(m, separate_hanging=True, merge_criterion=ConvexityCriterion())),
]


def load(mesh_class, base):
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        mesh = mesh_class(f"{base}.node", f"{base}.face", f"{base}.ele", f"{base}.edge")
    return mesh, time.perf_counter() - t0


# Mean of each metric among the polyhedra with the same number of tetrahedra,
# to compare algorithms without the effect of the polyhedron size
def by_size(sizes, sol, ker, er):
    groups = defaultdict(list)
    for i, n in enumerate(sizes):
        groups[n].append(i)
    return {n: dict(polyhedra=len(idx),
                    convex_pct=100 * sum(sol[i] >= 1 - EPS for i in idx) / len(idx),
                    solidity_mean=statistics.mean(sol[i] for i in idx),
                    kernel_rate=100 * sum(ker[i] > 0 for i in idx) / len(idx),
                    kernel_ratio_mean=statistics.mean(ker[i] for i in idx),
                    edge_ratio_mean=statistics.mean(er[i] for i in idx))
            for n, idx in sorted(groups.items())}


# out: path prefix of the exported polyhedral mesh (VISF and polyhedra index
# for Camaron, which leave the mesh unchanged), or None to skip the export
def run(name, mesh, builder, load_s, out=None):
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        polylla = builder(mesh)
    build_s = time.perf_counter() - t0
    if out is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            polylla.printVISF_camaron(f"{out}_camaron.visf")
            polylla.printPolyhedraIndex_camaron(f"{out}_camaron.txt")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        errors = polylla.validate()
    non_manifold = int(log.getvalue().split("non-manifold edges:")[1].split()[0])

    t0 = time.perf_counter()
    polys = [p.tetras for p in polylla.polyhedral_mesh]
    sizes = [len(p) for p in polys]
    faces = [len(polyhedron_faces(mesh, p)) for p in polys]
    sol = [float(solidity(mesh, p)) for p in polys]
    ker = [float(kernel_ratio(mesh, p)) for p in polys]
    er = [float(edge_ratio(mesh, p)) for p in polys]
    area = [float(convexity_index(mesh, p)) for p in polys]
    metrics_s = time.perf_counter() - t0

    n = len(polys)
    non_simple = getattr(polylla, "polyhedra_with_barriers", getattr(polylla, "polyhedra_with_hanging", 0))
    return dict(
        algorithm=name, polyhedra=n,
        reduction_pct=100 * (1 - n / mesh.n_tetrahedrons),
        tetra_rate=100 * sizes.count(1) / mesh.n_tetrahedrons,
        tets_per_polyhedron_mean=statistics.mean(sizes), tets_per_polyhedron_median=statistics.median(sizes),
        tets_per_polyhedron_min=min(sizes), tets_per_polyhedron_max=max(sizes),
        faces_per_polyhedron_mean=statistics.mean(faces), faces_per_polyhedron_min=min(faces),
        faces_per_polyhedron_max=max(faces),
        edge_ratio_mean=statistics.mean(er), edge_ratio_min=min(er), edge_ratio_max=max(er),
        kernel_rate=100 * sum(k > 0 for k in ker) / n,
        kernel_ratio_mean=statistics.mean(ker), kernel_ratio_min=min(ker),
        solidity_mean=statistics.mean(sol), convex_pct=100 * sum(s >= 1 - EPS for s in sol) / n,
        area_index_mean=statistics.mean(area),
        non_simple_polyhedra=non_simple,
        validate_errors=errors, non_manifold_polyhedra=non_manifold,
        by_size=by_size(sizes, sol, ker, er),
        read_time_s=load_s, build_time_s=build_s, metrics_time_s=metrics_s,
    )


def report(results):
    cols = [("polyhedra", "{:>9}"), ("reduction_pct", "{:>7.1f}"), ("tetra_rate", "{:>7.2f}"),
            ("tets_per_polyhedron_mean", "{:>7.2f}"), ("faces_per_polyhedron_mean", "{:>7.2f}"),
            ("edge_ratio_mean", "{:>7.3f}"), ("kernel_rate", "{:>7.1f}"), ("kernel_ratio_mean", "{:>7.3f}"),
            ("solidity_mean", "{:>7.3f}"), ("non_simple_polyhedra", "{:>7}"), ("validate_errors", "{:>5}"),
            ("read_time_s", "{:>7.1f}"), ("build_time_s", "{:>7.1f}")]
    head = ["polys", "red%", "tetra%", "tet/pol", "fac/pol", "er", "kern%", "ker", "sol", "nonSimp", "err",
            "t.read", "t.build"]
    widths = [9, 7, 7, 7, 7, 7, 7, 7, 7, 7, 5, 7, 7]
    print(f"{'mesh':<20}{'algorithm':<16}" + "".join(f"{h:>{w}}" for h, w in zip(head, widths)))
    for r in results:
        for c in r["runs"]:
            print(f"{r['mesh']:<20}{c['algorithm']:<16}" + "".join(fmt.format(c[k]) for k, fmt in cols))


if __name__ == "__main__":
    # Mesh names to run only those (their results replace or are added to the
    # existing ones); by default, every mesh of the catalog
    names = sys.argv[1:]
    entries = [m for m in catalog() if not names or m["mesh"] in names]
    order = {m["mesh"]: i for i, m in enumerate(catalog())}
    previous = []
    if names and RESULTS.exists():
        with open(RESULTS, encoding="utf-8") as f:
            previous = [r for r in json.load(f) if r["mesh"] not in names]
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for entry in entries:
        base = input_path(entry)
        runs = []
        for alg, cls, builder in ALGORITHMS:
            mesh, load_s = load(cls, base)   # fresh mesh: algorithms may store data in it
            out = OUT / f"{entry['mesh']}_{alg.replace(' ', '_')}"
            runs.append(run(alg, mesh, builder, load_s, out))
        results.append(dict(mesh=entry["mesh"], type=entry["type"], params=params(entry),
                            points=mesh.n_nodes, tetrahedra=mesh.n_tetrahedrons, runs=runs))
        print("done", entry["mesh"], flush=True)
        merged = sorted(previous + results, key=lambda r: order.get(r["mesh"], len(order)))
        with open(RESULTS, "w", encoding="utf-8") as f:   # saved after each mesh
            json.dump(merged, f, ensure_ascii=False, indent=2)
    report(results)
