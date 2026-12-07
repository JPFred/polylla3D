# Complexity study: build time per phase of Polylla 3D Face and Edge on
# quality and grid meshes of increasing size. Each run is repeated REPEATS
# times and the median time is kept. No quality metrics are computed.

import contextlib
import io
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from final_experiments import ALGORITHMS, load  # noqa: E402
from generate_quality_meshes import quality_mesh  # noqa: E402
from generate_grid_meshes import grid_mesh  # noqa: E402

# Generated meshes go to data/experiments/ (ignored by git)
OUT = ROOT / "data" / "experiments" / "complexity"
RESULTS = ROOT / "experiments" / "results" / "complexity_study.json"
REPEATS = 3

# Quality meshes (q = 2.0): name -> maximum tetrahedron volume (-a). The name
# gives the approximate number of points; the JSON stores the real one.
QUALITY = {"1000quality": 0.00038, "2000quality": 0.00019, "5000quality": 0.0000695,
           "10000quality": 0.000033, "20000quality": 0.0000165, "50000quality": 0.000006279}
# Grid meshes: name -> points per axis
GRID = {"1000grid": 10, "2197grid": 13, "4913grid": 17, "10648grid": 22, "19683grid": 27, "50653grid": 37}


# Median times of REPEATS runs: reading the mesh and each phase of the algorithm
def measure(name, mesh_class, builder, base):
    loads, phases = [], []
    for _ in range(REPEATS):
        mesh, load_s = load(mesh_class, base)
        with contextlib.redirect_stdout(io.StringIO()):
            polylla = builder(mesh)
        loads.append(load_s)
        phases.append(polylla.times)
    times = {k: statistics.median(p[k] for p in phases) for k in phases[0]}
    sizes = [len(p.tetras) for p in polylla.polyhedral_mesh]
    return mesh, dict(
        algoritmo=name, lectura_s=statistics.median(loads), fases_s=times, construccion_s=sum(times.values()),
        poliedros=len(sizes), solos=sizes.count(1),
        reparados=getattr(polylla, "polyhedra_with_barriers", getattr(polylla, "polyhedra_with_hanging", 0)),
        solos_unidos=getattr(polylla, "merged_singles", 0),
    )


def report(results):
    print(f"{'malla':<14}{'algoritmo':<16}{'tetras':>8}{'lectura':>9}{'constr.':>9}  fases")
    for r in results:
        for c in r["corridas"]:
            phases = "  ".join(f"{k} {v:.2f}" for k, v in c["fases_s"].items())
            print(f"{r['malla']:<14}{c['algoritmo']:<16}{r['tetraedros']:>8}{c['lectura_s']:>9.2f}"
                  f"{c['construccion_s']:>9.2f}  {phases}")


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
            mesh, run = measure(alg, cls, builder, base)
            runs.append(run)
        results.append(dict(malla=name, tipo=kind, params=params, puntos=mesh.n_nodes,
                            tetraedros=mesh.n_tetrahedrons, caras=mesh.n_faces, aristas=mesh.n_edges,
                            repeticiones=REPEATS, corridas=runs))
        print("listo", name, flush=True)
        with open(RESULTS, "w", encoding="utf-8") as f:   # saved after each mesh
            json.dump(results, f, ensure_ascii=False, indent=2)
    report(results)
