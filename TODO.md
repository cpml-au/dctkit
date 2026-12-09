# Mesh optimization priorities

1. [ ] **Sort and number faces once per degree.** In `compute_boundary_COO`, assign a face ID whenever the vertex tuple changes in the sorted face list. Reuse those IDs in `compute_simplices_faces` to build the cell-to-face table. Verify identical simplex numbering, boundary signs, and local face order. Compare constructor time and peak resident memory on the same tetrahedral mesh before and after the change.

2. [ ] **Build dual adjacency from the boundary matrix.** In `get_S_dual`, read the incident cell IDs from the top-dimensional COO entries grouped by face. This replaces a scan of all cells for each face with a single pass over the incidences. Preserve the boundary placeholder and the ordering of interior cell pairs, since the upwind flat uses the first cell. Compare the dual adjacency and upwind weights with the current implementation.

3. [ ] **Compute edge circumcenters directly.** In `circumcenter`, use the midpoint and barycentric weights `(0.5, 0.5)` for nondegenerate edges. Preserve the current behavior for coincident endpoints. Verify edge centers in 1D, 2D, and 3D embeddings and check the resulting signed Hodge diagonals. Measure both edge circumcenter time and total `get_hodge_star()` time.
