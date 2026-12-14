# Experiments

Quality experiments for Polylla 3D Face and Edge.

- generate_quality_meshes.py: quality meshes of the unit cube with TetGen
  (-pq, -a); by default writes the small 43quality mesh to data/input/.
- generate_grid_meshes.py: uniform grid meshes of the unit cube (n points
  per axis) tetrahedralized with TetGen; by default writes the small 27grid
  mesh to data/input/.
- neighbor_study.py: face and edge neighbors of the single-tetrahedron
  polyhedra of PolyllaEdge (quality and random meshes, 1000-10000
  points). Writes results/neighbor_study.json.
- merge_comparison.py: PolyllaEdge (separating hanging polyhedra) without
  the merge phase of single tetrahedra and with it, once per merge criterion
  (convexity, largest_face, equilateral_face, kernel), on quality meshes of
  1000-10000 points. Reports solidity, kernel ratio and edge ratio, overall
  and by polyhedron size. Writes results/merge_comparison.json.
- final_experiments.py: PolyllaFace (criterion are1) and PolyllaEdge
  (separating hanging polyhedra, without and with the convexity merge) on
  quality and grid meshes of about 1000-10000 points, with the same metrics
  for every run and separate times for reading, building and metrics.
  Writes results/final_experiments.json.
- complexity_study.py: build time per phase of PolyllaFace and PolyllaEdge
  (the same three algorithms as final_experiments.py) on quality and grid
  meshes of about 1000-50000 points, with the median of 3 repetitions, plus
  the time to read the mesh. Writes results/complexity_study.json.
- notebooks/final_experiments_analysis.ipynb (pending): tables and figures
  built from results/final_experiments.json.
- compare_tetgen_versions.py: TetGen 1.6 (tetgen/), 1.5.1 (tetgen151/) and
  a development version from Hang Si (tetgen151_2/) on the same quality
  parameters (radius-edge ratio 1.5 and 2.0, minimum dihedral angle
  none/10/20, three maximum volumes): whether TetGen finishes, mesh size,
  real tetrahedron quality and volume range. Writes
  results/tetgen_versions.json. 25 and 30 degrees were dropped: no version
  finishes with them.
- calibrate_tetgen151.py: finds, by bisection, the maximum volume (-a) that
  gives about 1000, 5000 and 10000 points with TetGen 1.5.1, for each radius-edge
  ratio (1.5, 2.0) and minimum dihedral angle (none, 10, 20). Regenerates each
  calibrated mesh in data/experiments/tetgen151/ and records its size,
  tetrahedron quality and volume range. Writes
  results/tetgen151_calibration.json, the input of the O4 experiments.
- export_tetgen151_camaron.py: writes the calibrated TetGen 1.5.1 meshes as
  VISF files for a visual check in Camaron, each tetrahedron as a polyhedron
  with its own outward faces. By default exports the 5000 point meshes; pass
  mesh names to export others. Writes <mesh>_camaron.visf next to each mesh.
- generate_test_cases.py: small controlled test cases with a known
  expected result (for now, a hexagonal bipyramid with a barrier face that
  Face must repair into 2 polyhedra). Writes to data/test_cases/.
- results/: JSON results, versioned.

legacy/results/ holds Magdalena's original results. They use the same input
meshes as her thesis, but their values do not match the tables of the thesis
(probably another version of the code), so the baseline for Face is the rerun
in final_experiments.py.
