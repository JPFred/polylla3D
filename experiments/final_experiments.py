# Final experiments: Polylla 3D Face (criterion are1, the best one in Alvarez's
# thesis) and Edge (without and with the merge phase of single tetrahedra) on
# quality and uniform grid meshes, with the same metrics for every run.
# Times are measured separately for reading the mesh, building the polyhedral
# mesh and computing the metrics.

import contextlib
import io
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from newMesh import EdgeTetrahedronMesh, FaceTetrahedronMesh  # noqa: E402
from PolyllaFace import PolyllaFace  # noqa: E402
from PolyllaEdge import PolyllaEdge  # noqa: E402
from merge_criteria import ConvexityCriterion  # noqa: E402
from metrics import convexity_index, edge_ratio, kernel_ratio, polyhedron_faces, solidity  # noqa: E402
from generate_quality_meshes import quality_mesh  # noqa: E402
from generate_grid_meshes import grid_mesh  # noqa: E402
from merge_comparison import by_size  # noqa: E402

# Generated meshes go to data/experiments/ (ignored by git)
OUT = ROOT / "data" / "experiments" / "final"
RESULTS = ROOT / "experiments" / "results" / "final_experiments.json"
EPS = 1e-9

# Quality meshes (q = 2.0): name -> maximum tetrahedron volume (-a)
QUALITY = {"1000quality": 0.00038, "5000quality": 0.0000695, "10000quality": 0.000033}
# Grid meshes: name -> points per axis
GRID = {"1000grid": 10, "4913grid": 17, "10648grid": 22}

# (name, mesh class, builder)
ALGORITHMS = [
    ("face are1", FaceTetrahedronMesh, lambda m: PolyllaFace(m, "are1")),
    ("edge sin union", EdgeTetrahedronMesh, lambda m: PolyllaEdge(m, separate_hanging=True)),
    ("edge convexity", EdgeTetrahedronMesh,
     lambda m: PolyllaEdge(m, separate_hanging=True, merge_criterion=ConvexityCriterion())),
]


def load(mesh_class, base):
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        mesh = mesh_class(f"{base}.node", f"{base}.face", f"{base}.ele", f"{base}.edge")
    return mesh, time.perf_counter() - t0


def run(name, mesh, builder, load_s):
    t0 = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        polylla = builder(mesh)
    build_s = time.perf_counter() - t0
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
        algoritmo=name, poliedros=n,
        reduccion=100 * (1 - n / mesh.n_tetrahedrons),
        tetra_rate=100 * sizes.count(1) / mesh.n_tetrahedrons,
        tets_por_poliedro_media=statistics.mean(sizes), tets_por_poliedro_mediana=statistics.median(sizes),
        tets_por_poliedro_max=max(sizes),
        caras_por_poliedro_media=statistics.mean(faces), caras_por_poliedro_max=max(faces),
        edge_ratio_media=statistics.mean(er), edge_ratio_min=min(er),
        kernel_rate=100 * sum(k > 0 for k in ker) / n,
        kernel_ratio_media=statistics.mean(ker), kernel_ratio_min=min(ker),
        solidez_media=statistics.mean(sol), convexos_pct=100 * sum(s >= 1 - EPS for s in sol) / n,
        indice_area_media=statistics.mean(area),
        poliedros_no_simples=non_simple,
        errores_validate=errors, poliedros_no_manifold=non_manifold,
        por_tamano=by_size(sizes, sol, ker, er),
        tiempo_lectura_s=load_s, tiempo_construccion_s=build_s, tiempo_metricas_s=metrics_s,
    )


def report(results):
    cols = [("poliedros", "{:>9}"), ("reduccion", "{:>7.1f}"), ("tetra_rate", "{:>7.2f}"),
            ("tets_por_poliedro_media", "{:>7.2f}"), ("caras_por_poliedro_media", "{:>7.2f}"),
            ("edge_ratio_media", "{:>7.3f}"), ("kernel_rate", "{:>7.1f}"), ("kernel_ratio_media", "{:>7.3f}"),
            ("solidez_media", "{:>7.3f}"), ("poliedros_no_simples", "{:>7}"), ("errores_validate", "{:>5}"),
            ("tiempo_lectura_s", "{:>7.1f}"), ("tiempo_construccion_s", "{:>7.1f}")]
    head = ["polys", "red%", "tetra%", "tet/pol", "car/pol", "er", "kern%", "ker", "sol", "noSimp", "err",
            "t.lect", "t.cons"]
    widths = [9, 7, 7, 7, 7, 7, 7, 7, 7, 7, 5, 7, 7]
    print(f"{'malla':<12}{'algoritmo':<16}" + "".join(f"{h:>{w}}" for h, w in zip(head, widths)))
    for r in results:
        for c in r["corridas"]:
            print(f"{r['malla']:<12}{c['algoritmo']:<16}" + "".join(fmt.format(c[k]) for k, fmt in cols))


if __name__ == "__main__":
    inputs = [(name, "quality", {"q": 2.0, "a": vol}, lambda n=name, v=vol: quality_mesh(n, v, OUT))
              for name, vol in QUALITY.items()]
    inputs += [(name, "grid", {"puntos_por_eje": k}, lambda n=name, k=k: grid_mesh(n, k, OUT))
               for name, k in GRID.items()]
    results = []
    for name, kind, params, generate in inputs:
        base = generate()
        runs = []
        for alg, cls, builder in ALGORITHMS:
            mesh, load_s = load(cls, base)   # fresh mesh: algorithms may store data in it
            runs.append(run(alg, mesh, builder, load_s))
        results.append(dict(malla=name, tipo=kind, params=params, puntos=mesh.n_nodes,
                            tetraedros=mesh.n_tetrahedrons, corridas=runs))
        print("listo", name, flush=True)
        with open(RESULTS, "w", encoding="utf-8") as f:   # saved after each mesh
            json.dump(results, f, ensure_ascii=False, indent=2)
    report(results)
