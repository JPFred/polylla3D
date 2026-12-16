# Compares PolyllaEdge without the merge phase of single tetrahedra and with it,
# once per merge criterion, on the catalog quality meshes of 1000, 5000 and
# 10000 points with q = 2.0 and no angle bound.

import contextlib
import io
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from newMesh import EdgeTetrahedronMesh  # noqa: E402
from PolyllaEdge import PolyllaEdge  # noqa: E402
from merge_criteria import ConvexityCriterion, LargestFaceCriterion, EquilateralFaceCriterion, KernelCriterion  # noqa: E402
from metrics import convexity_index, edge_ratio, kernel_ratio, solidity  # noqa: E402
from final_experiments import EPS, by_size, load  # noqa: E402
from meshes import OUTPUT, catalog, input_path, params  # noqa: E402

RESULTS = ROOT / "experiments" / "results" / "merge_comparison.json"
OUT = OUTPUT / "merge_comparison"     # polyhedral mesh of each criterion, for Camaron
SIZES = [1000, 5000, 10000]
CRITERIA = [ConvexityCriterion(), LargestFaceCriterion(), EquilateralFaceCriterion(), KernelCriterion()]


# out: path prefix of the exported polyhedral mesh (VISF and polyhedra index
# for Camaron, which leave the mesh unchanged), or None to skip the export
def run(mesh, criterion, out=None):
    t0 = time.time()
    edge = PolyllaEdge(mesh, separate_hanging=True, merge_criterion=criterion)
    elapsed = time.time() - t0
    if out is not None:
        with contextlib.redirect_stdout(io.StringIO()):
            edge.printVISF_camaron(f"{out}_camaron.visf")
            edge.printPolyhedraIndex_camaron(f"{out}_camaron.txt")
    with contextlib.redirect_stdout(io.StringIO()) as log:
        errors = edge.validate()
    non_manifold = int(log.getvalue().split("non-manifold edges:")[1].split()[0])
    polys = edge.polyhedral_mesh
    sizes = [len(p.tetras) for p in polys]
    sol = [float(solidity(mesh, p.tetras)) for p in polys]
    area = [float(convexity_index(mesh, p.tetras)) for p in polys]
    ker = [float(kernel_ratio(mesh, p.tetras)) for p in polys]
    er = [float(edge_ratio(mesh, p.tetras)) for p in polys]
    return dict(
        criterion=criterion.name if criterion else "no merge",
        polyhedra=len(polys), single_tetrahedra=sizes.count(1),
        tets_per_polyhedron_mean=statistics.mean(sizes), tets_per_polyhedron_max=max(sizes),
        size_counts=dict(sorted(Counter(sizes).items())),
        convex=sum(s >= 1 - EPS for s in sol), convex_pct=100 * sum(s >= 1 - EPS for s in sol) / len(polys),
        convex_multi=sum(s >= 1 - EPS for s, n in zip(sol, sizes) if n > 1),
        solidity_mean=statistics.mean(sol), solidity_median=statistics.median(sol), solidity_min=min(sol),
        area_index_mean=statistics.mean(area), area_index_min=min(area), area_index_max=max(area),
        kernel_rate=100 * sum(k > 0 for k in ker) / len(polys),
        kernel_ratio_mean=statistics.mean(ker), kernel_ratio_min=min(ker),
        edge_ratio_mean=statistics.mean(er), edge_ratio_min=min(er),
        by_size=by_size(sizes, sol, ker, er),
        validate_errors=errors, non_manifold_polyhedra=non_manifold,
        merged=edge.merged_singles, paired=edge.paired_singles, unmerged=edge.unmerged_singles,
        time_s=elapsed,
    )


def report(results):
    cols = [("polyhedra", "{:>9}"), ("single_tetrahedra", "{:>6}"), ("tets_per_polyhedron_mean", "{:>8.2f}"),
            ("tets_per_polyhedron_max", "{:>6}"), ("convex_multi", "{:>8}"), ("convex_pct", "{:>8.1f}"),
            ("solidity_mean", "{:>8.4f}"), ("solidity_min", "{:>8.4f}"), ("area_index_mean", "{:>8.4f}"),
            ("kernel_rate", "{:>7.1f}"), ("kernel_ratio_mean", "{:>8.4f}"), ("edge_ratio_mean", "{:>8.4f}"),
            ("validate_errors", "{:>5}"), ("non_manifold_polyhedra", "{:>5}"), ("merged", "{:>6}"),
            ("paired", "{:>7}"), ("time_s", "{:>7.1f}")]
    head = ["polys", "single", "tet/pol", "max", "conv>1", "%conv", "sol.mean", "sol.min", "area", "kern%",
            "ker.mean", "er.mean", "err", "nm", "merged", "paired", "t(s)"]
    widths = [9, 6, 8, 6, 8, 8, 8, 8, 8, 7, 8, 8, 5, 5, 6, 7, 7]
    print(f"{'mesh':<20}{'criterion':<18}" + "".join(f"{h:>{w}}" for h, w in zip(head, widths)))
    for r in results:
        for c in r["runs"]:
            print(f"{r['mesh']:<20}{c['criterion']:<18}" + "".join(fmt.format(c[k]) for k, fmt in cols))


# Metrics by polyhedron size, one row per criterion; groups with fewer than
# min_group polyhedra are skipped because their means are not reliable
def report_by_size(results, min_group=30):
    print(f"\n{'mesh':<20}{'tets':>5}  {'criterion':<18}{'polys':>7}{'%conv':>7}{'sol.mean':>9}"
          f"{'kern%':>7}{'ker.mean':>9}{'er.mean':>8}")
    for r in results:
        for n in sorted({n for c in r["runs"] for n in c["by_size"]}):
            for c in r["runs"]:
                g = c["by_size"].get(n)
                if g is None or g["polyhedra"] < min_group:
                    continue
                print(f"{r['mesh']:<20}{n:>5}  {c['criterion']:<18}{g['polyhedra']:>7}{g['convex_pct']:>7.1f}"
                      f"{g['solidity_mean']:>9.4f}{g['kernel_rate']:>7.1f}{g['kernel_ratio_mean']:>9.4f}"
                      f"{g['edge_ratio_mean']:>8.4f}")


if __name__ == "__main__":
    entries = [m for n in SIZES for m in catalog(type="quality", target_points=n, q=2.0, angle=None)]
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for entry in entries:
        mesh, _ = load(EdgeTetrahedronMesh, input_path(entry))
        prefix = OUT / f"{entry['mesh']}_edge"
        runs = [run(mesh, None, f"{prefix}_no_merge")] + [run(mesh, c, f"{prefix}_{c.name}") for c in CRITERIA]
        results.append(dict(mesh=entry["mesh"], params=dict(params(entry), separate_hanging=True),
                            points=mesh.n_nodes, tetrahedra=mesh.n_tetrahedrons, runs=runs))
        print("done", entry["mesh"], flush=True)
    with open(RESULTS, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    report(results)
    report_by_size(results)
