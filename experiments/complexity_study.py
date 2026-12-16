# Complexity study: build time per phase of Polylla 3D Face and Edge on the
# catalog meshes of increasing size (quality meshes with q = 2.0 and no angle
# bound, and grid meshes). Each run is repeated REPEATS times and the median
# time is kept. No quality metrics are computed.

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
from meshes import catalog, input_path, params  # noqa: E402

RESULTS = ROOT / "experiments" / "results" / "complexity_study.json"
REPEATS = 3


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
        algorithm=name, read_time_s=statistics.median(loads), phase_times_s=times,
        build_time_s=sum(times.values()), polyhedra=len(sizes), single_tetrahedra=sizes.count(1),
        repaired=getattr(polylla, "polyhedra_with_barriers", getattr(polylla, "polyhedra_with_hanging", 0)),
        merged_singles=getattr(polylla, "merged_singles", 0),
    )


def report(results):
    print(f"{'mesh':<20}{'algorithm':<16}{'tetras':>8}{'read':>9}{'build':>9}  phases")
    for r in results:
        for c in r["runs"]:
            phases = "  ".join(f"{k} {v:.2f}" for k, v in c["phase_times_s"].items())
            print(f"{r['mesh']:<20}{c['algorithm']:<16}{r['tetrahedra']:>8}{c['read_time_s']:>9.2f}"
                  f"{c['build_time_s']:>9.2f}  {phases}")


if __name__ == "__main__":
    entries = catalog(type="quality", q=2.0, angle=None) + catalog(type="grid")
    results = []
    for entry in entries:
        base = input_path(entry)
        runs = []
        for alg, cls, builder in ALGORITHMS:
            mesh, run = measure(alg, cls, builder, base)
            runs.append(run)
        results.append(dict(mesh=entry["mesh"], type=entry["type"], params=params(entry),
                            points=mesh.n_nodes, tetrahedra=mesh.n_tetrahedrons, faces=mesh.n_faces,
                            edges=mesh.n_edges, repeats=REPEATS, runs=runs))
        print("done", entry["mesh"], flush=True)
        with open(RESULTS, "w", encoding="utf-8") as f:   # saved after each mesh
            json.dump(results, f, ensure_ascii=False, indent=2)
    report(results)
