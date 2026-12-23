# Figure of typical polyhedra: the worst (lowest solidity), the median and the
# largest convex polyhedron built by Face (are1) and by Edge + convexity on one
# mesh of the catalog. Each polyhedron is drawn with its boundary faces and its
# convex hull as gray lines, so the volume missing to be convex is visible.
# Usage: python experiments/typical_polyhedra.py [mesh name]

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from scipy.spatial import ConvexHull

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))
from final_experiments import ALGORITHMS, EPS, load  # noqa: E402
from metrics import (edge_ratio, kernel_ratio, polyhedron_faces, polyhedron_vertices,  # noqa: E402
                     solidity, vertex_coords)
from meshes import catalog, input_path  # noqa: E402

FIGURE = ROOT / "notebooks" / "figures" / "poliedros_tipicos.png"
SHOWN = {"face are1": ("Face", "#257de0"), "edge convexity": ("Edge + convexity", "#00b894")}


def comma(v):
    return f"{v:.2f}".replace(".", ",")


# Worst, median and largest convex polyhedron by solidity, as (label, tetras, solidity)
def typical(mesh, polys):
    sol = [float(solidity(mesh, t)) for t in polys]
    order = sorted(range(len(polys)), key=lambda i: sol[i])
    convex = [i for i in order if sol[i] >= 1 - EPS]
    picks = [("Peor", order[0]), ("Mediana", order[len(order) // 2]),
             ("Convexo más grande", max(convex, key=lambda i: len(polys[i])))]
    return [(label, polys[i], sol[i]) for label, i in picks]


# Boundary surface and convex hull of the polyhedron as pyvista meshes
def surfaces(mesh, tetras):
    vertices = polyhedron_vertices(mesh, tetras)
    index = {v: k for k, v in enumerate(vertices)}
    points = np.array([vertex_coords(mesh, v) for v in vertices])
    faces = [(mesh.face_list[f].v1, mesh.face_list[f].v2, mesh.face_list[f].v3)
             for f in polyhedron_faces(mesh, tetras)]
    surface = pv.PolyData(points, np.hstack([[3, *(index[v] for v in f)] for f in faces]))
    hull = pv.PolyData(points, np.hstack([[3, *s] for s in ConvexHull(points).simplices]))
    # only the edges between non coplanar hull triangles, that is, the real hull edges
    hull_edges = hull.extract_feature_edges(feature_angle=1, boundary_edges=False,
                                            manifold_edges=False, non_manifold_edges=False)
    return surface, hull_edges


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "10000quality_q20d0"
    entry = next(m for m in catalog() if m["mesh"] == name)
    plotter = pv.Plotter(shape=(2, 3), off_screen=True, window_size=(2400, 1600), border=False)
    plotter.set_background("white")
    shown = [a for a in ALGORITHMS if a[0] in SHOWN]
    for row, (alg, cls, builder) in enumerate(shown):
        mesh, _ = load(cls, input_path(entry))
        with contextlib.redirect_stdout(io.StringIO()):
            polylla = builder(mesh)
        label_alg, color = SHOWN[alg]
        for col, (label, tetras, sol) in enumerate(typical(mesh, [p.tetras for p in polylla.polyhedral_mesh])):
            surface, hull_edges = surfaces(mesh, tetras)
            ker, er = float(kernel_ratio(mesh, tetras)), float(edge_ratio(mesh, tetras))
            print(f"{alg:<16}{label:<20}tets={len(tetras):<3} solidity={sol:.3f} kernel={ker:.3f} edge_ratio={er:.3f}")
            plotter.subplot(row, col)
            plotter.add_mesh(surface, color=color, show_edges=True, edge_color="#333333", line_width=2)
            plotter.add_mesh(hull_edges, color="#999999", line_width=1.5)
            plotter.add_text(f"{label_alg}: {label.lower()}\n{len(tetras)} tetraedros, solidez {comma(sol)}\n"
                             f"kernel ratio {comma(ker)}, edge ratio {comma(er)}",
                             font_size=11, color="#222222", position="upper_left")
            plotter.camera_position = "iso"
            plotter.reset_camera()
            plotter.camera.zoom(0.85)
    FIGURE.parent.mkdir(parents=True, exist_ok=True)
    plotter.screenshot(str(FIGURE))
    print("saved", FIGURE)
