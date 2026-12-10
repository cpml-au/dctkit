# TODO

## Mesh optimization priorities

1. [ ] **Sort and number faces once per degree.** In `compute_boundary_COO`, assign a face ID whenever the vertex tuple changes in the sorted face list. Reuse those IDs in `compute_simplices_faces` to build the cell-to-face table. Verify identical simplex numbering, boundary signs, and local face order. Compare constructor time and peak resident memory on the same tetrahedral mesh before and after the change.

2. [ ] **Build dual adjacency from the boundary matrix.** In `get_S_dual`, read the incident cell IDs from the top-dimensional COO entries grouped by face. This replaces a scan of all cells for each face with a single pass over the incidences. Preserve the boundary placeholder and the ordering of interior cell pairs, since the upwind flat uses the first cell. Compare the dual adjacency and upwind weights with the current implementation.

3. [ ] **Compute edge circumcenters directly.** In `circumcenter`, use the midpoint and barycentric weights `(0.5, 0.5)` for nondegenerate edges. Preserve the current behavior for coincident endpoints. Verify edge centers in 1D, 2D, and 3D embeddings and check the resulting signed Hodge diagonals. Measure both edge circumcenter time and total `get_hodge_star()` time.

## DEC theory chapter priorities

1. [ ] **The cochain complex.** Show how the oriented boundary of a triangle gives $\partial^2=0$ and, by transposition, $d_h^2=0$. Explain why a discrete gradient has zero circulation around each face. Use Stokes’ theorem to connect the discrete coboundary to the continuous exterior derivative through the de Rham map, $d_h\mathcal R\omega=\mathcal R(d\omega)$.

2. [ ] **The discrete wedge product.** Define the primal product of a $p$-cochain and a $q$-cochain. Work through $0\wedge1$ on an edge and $1\wedge1$ on a triangle, then connect the edge formula to the Burgers flux. Explain graded commutativity, show how associativity can fail, and document DCTKit’s dual-wedge limitation to total degree at most one.

3. [ ] **Boundary conditions and discrete integration by parts.** Use the Poisson example to show how prescribed values and prescribed normal fluxes enter the assembled balance. Connect boundary fluxes to the closure of dual cells. For a pure Neumann problem on a connected mesh, derive the source–flux compatibility condition and explain the constant nullspace.

4. [ ] **Signed dual volumes and the Hodge inner product.** Show how circumcentric dual volumes determine the diagonal Hodge weights. Explain when the star is invertible (all weights are nonzero) and when its quadratic form defines a positive energy (all weights are positive).

5. [ ] **Cohomology, harmonic cochains, and Hodge decomposition.** Use an annulus to exhibit a closed edge cochain with nonzero circulation around the hole. Explain why it cannot be exact. State the boundary conditions, introduce the exact, coexact, and harmonic components, and relate harmonic cochains to the kernel of the discrete Laplacian.

### Extension for a Navier–Stokes example

- [ ] **Contraction and the discrete Lie derivative.** Build on the wedge section to define a discrete contraction of edge velocity with face vorticity. Explain the numerical choice involved in the contraction and use Cartan’s formula, $\mathcal L_u=d\iota_u+\iota_ud$, to derive vorticity transport.
