# Discrete Exterior Calculus

Exterior Calculus (EC) {ref}`[1] <abraham1988manifolds>`, also known as the calculus of differential forms, is a powerful mathematical framework for formulating and analyzing problems involving geometry and topology. Developed to generalize classical vector calculus, EC provides a coordinate-free approach particularly suited for manifold settings.

Central in EC is the concept of a *differential form*. Basically, a differential $k$-form is an object that can be integrated over $k$-dimensional manifolds. The primary operations in EC include:

- The **exterior derivative** $\mathrm{d}$: a generalization of gradient, curl, and divergence.
- The **wedge product** $\wedge$: an associative, bilinear, and antisymmetric product of forms.
- The **Hodge star** $\star$: maps $k$-forms to $(n-k)$-forms on an $n$-dimensional oriented Riemannian manifold.

EC provides a general and unified approach, which is particularly useful in fields such as differential geometry, topology, and theoretical physics. {ref}`Table 1 <dec-tab-vc-vs-ec>` shows a comparison between vector and exterior calculus.

While EC provides a powerful and elegant continuous framework, a discrete counterpart is needed for practical applications (*e.g.*, in computational physics).
Discrete Exterior Calculus (DEC) {ref}`[2] <hirani2003discrete>`, {ref}`[3] <desbrun2005discrete>` is exactly the discrete version of EC. It operates on simplicial complexes (which play the role of the manifolds for EC) and maintains the geometric and topological structure of the continuous counterpart.
Most importantly, DEC is inherently a discrete framework that bypasses the need for a differential formulation of physical theories. As a result, local conservation laws are naturally and strongly enforced, without requiring the discretization of differential operators {ref}`[4] <tonti2013mathematical>`.
In {ref}`[5] <griebel2017upwind>` the authors show that DEC can be specialized into other well-known numerical methods, such as finite volume and finite difference methods. {ref}`Table 2 <dec-tab-fem-vs-dec>` compares DEC with the Finite Element Method (FEM), another popular choice for the discretization of Partial Differential Equations (PDE).

(dec-tab-vc-vs-ec)=
**Table 1.** Overview of the key differences between vector and exterior calculus.

| Feature | Vector Calculus | Exterior Calculus |
| --- | --- | --- |
| Differentiation | $\nabla$, curl, div | Exterior derivative $\mathrm{d}$ |
| Integration domain | $\Omega \subset \mathbb{R}^n$ | $n$-manifolds |
| Variables | Vector fields | Differential forms |
| Product | Dot/cross products | Wedge product $\wedge$ |
| Stokes' theorem | Several variants | $\int_{\partial \Omega} \omega = \int_{\Omega} \mathrm{d}\omega$ |
| Operator identity | $\nabla \cdot (\nabla \times \mathbf{F}) = 0$ | $\mathrm{d}^2 = 0$ |
| Hodge star | Not used explicitly | Maps between dual degrees |
| Duality | Vector/tensor duality | $\star$ duality of forms |

This chapter is organized as follows. {ref}`DEC Fundamentals <dec-sec-dec>` presents the core concepts of DEC. {ref}`Application of DEC to Computational Physics: Examples <dec-sec-dec-examples>` collects examples of DEC applied to different physical problems. See the [dctkit overview](../readme.md) for an introduction to the library.

Let us fix the notation used in the following sections:

- $\mathcal{E}^n$ is an $n$-dimensional Euclidean space.
- $\mathcal{V}$ is the $n$-dimensional translation space of $\mathcal{E}^n$ with basis $\{\mathbf{e}_1, \dots, \mathbf{e}_n\}$.
- $\langle\langle \cdot , \cdot \rangle\rangle: \mathcal{V} \times \mathcal{V} \rightarrow \mathbb{R}$ is an inner product, *i.e.* a symmetric, positive-definite bilinear form.

(dec-sec-dec)=
## DEC Fundamentals

(dec-tab-fem-vs-dec)=
**Table 2.** Overview of the key differences between the Finite Element Method (FEM) and Discrete Exterior Calculus (DEC).

| Feature | FEM | DEC |
| --- | --- | --- |
| Mathematical foundation | Variational principles | Exterior calculus |
| Variables | Scalar/vector fields in $H^1$ | Cochains |
| Mesh structure | Triangular/quadrilateral | Simplicial complex |
| Differentiation | Weak derivatives | Coboundary |
| Metric dependency | In shape functions and integrals | In the Hodge star |
| Topological invariants | Not explicitly preserved | Naturally preserved |
| Local conservation laws | Enforced in weak form | Strongly enforced |

In this section we provide a gentle introduction to the fundamentals of Discrete Exterior Calculus (DEC). For further details on DEC, the reader is referred to {ref}`[2] <hirani2003discrete>`, {ref}`[6] <desbrun2006forms>`, {ref}`[3] <desbrun2005discrete>`, {ref}`[7] <crane2025discrete>`, {ref}`[8] <grady2010discrete>`.

### Discrete Domains

**Definition 1.** A **$p$-cell** $\sigma^p$ is defined as a set of points which is homeomorphic to a closed unit $p$-ball $B_p := \{x \in \mathbb{R}^p | ||x|| \leq 1\}$. The boundary of the $p$-cell $\partial \sigma^p$ is the portion of the cell which is mapped through the homeomorphism to $\partial B_p$.
When a $p$-cell consists of exactly $p+1$ vertices it is called a **$p$-simplex**.

We can think of a cell complex as the discrete counterpart of a manifold, in the sense that, within discrete calculus, it plays a role analogous to that of a manifold in classical exterior calculus.
Desbrun, Kanso, and Tong describe the additional neighborhood condition for a discrete manifold in §3.1.5 (pp. 43–44) of {ref}`[6] <desbrun2006forms>`.
Hirani gives the related definition of a *manifold-like simplicial complex* in Definition 2.3.9 of {ref}`[2] <hirani2003discrete>`.

**Definition 2.** A collection of cells defines a **cell complex** if it satisfies the following rules:

- The boundary of each $p$-cell (for $p > 0$) comprises the union of lower-order $p$-cells.
- The intersection of any two cells is either empty or a boundary element of both cells.

A **simplicial complex** is a cell complex in which every $p$-cell is a $p$-simplex. In {ref}`Figure 1 <dec-fig-sim-comp-example>` we report an example of a 2-simplicial complex alongside an example of a non-simplicial complex. Notice that the latter is not a simplicial complex because the intersection of two $1$-cells is not a boundary element of both cells.

```{figure} Figures/cell\ complex_vs_not_cell_complex.png
:name: dec-fig-sim-comp-example

**Figure 1.** An example of a $2$-simplicial complex (left) and a non-simplicial complex (right).
```

We now introduce some operative definitions that we are going to use in the following sections.

**Definition 3.** A **well-centered simplicial complex** is a simplicial cell-complex where the circumcenter of any $p$-simplex of the complex lies in its interior.

We will require that each $p$-cell is oriented and the orientation is specified by the order of nodes used to represent the $p$-cell. See pp. 42–44 of {ref}`[8] <grady2010discrete>` for more details in this regard.

**Definition 4.** We also introduce the following notation for $p$-simplices: $\sigma^q \prec \sigma^p$ if and only if $\sigma^q$ is a proper face of $\sigma^p$.

**Definition 5.** The **incidence matrix** $\mathsf{A}_p$ is the matrix which encodes which $p$-cells are incident to which $(p-1)$-cells in the $n$-complex and it is defined as

$$
\mathsf{A}_p(i,j) = \begin{cases}
0 \quad \text{if } \sigma^{p-1}_i \text{ is not on the boundary of } \sigma_j^p,\\
+1 \quad \text{if } \sigma^{p-1}_i \text{ is coherent with the induced orientation of } \sigma^p_j,\\
-1 \quad \text{if } \sigma^{p-1}_i \text{ is not coherent with the induced orientation of } \sigma^p_j.\\
\end{cases}
$$

```{figure} Figures/Oriented.png
:name: dec-fig-incidence-matrix

**Figure 2.** The $2$-simplicial complex of {ref}`Example 1 <dec-ex-inc-matrix>`.
```

(dec-ex-inc-matrix)=
**Example 1.** Let us see an explicit example to understand better the previous definition of incidence matrix. Consider the simplicial complex in {ref}`Figure 2 <dec-fig-incidence-matrix>`.
In this case, the incidence matrix $\mathsf{A}_1$ is

$$
\mathsf{A}_1 = \begin{bmatrix}
-1 & 0 & 1 & 0 & 1\\
1 & -1 & 0 & 0 & 0\\
0 & 1 & -1 & -1 & 0\\
0 & 0 & 0 & 1 & -1\\
\end{bmatrix}
$$

**Definition 6.** Let $K$ be a cell complex. A **$p$-chain** is an $n_p$-tuple of scalars which assigns a coefficient to each $p$-cell, where $n_p$ is the number of distinct $p$-cells in the complex. Each $p$-cell is referred to as a **basic chain**. The group of $p$-chains is denoted by $\mathcal{C}_p(K, \mathbb{R})$.

A $p$-chain $c_p$ can be expressed with respect to basic chains:

$$c_p = \sum_j c_p(\sigma^p_j) \sigma^p_j,$$

where $c_p(\sigma^p_j) \in \mathbb{R}$ and $\sigma^p_j$ is a basic chain for any $j$. Thus, any $p$-chain may be represented by an $n_p \times 1$ (row) vector $\mathsf{c}_p$. By applying the incidence matrix $\mathsf{A}_p$ to $\mathsf{c}_p$ we obtain a $(p-1)$-chain, *i.e.*, in components

$$\mathsf{c}_{p-1} = \mathsf{A}_p \mathsf{c}_p,$$

where $\mathsf{c}_{p-1}$ is the array of the coefficients of the **boundary** of the $p$-chain $c_p$. Hence, $\mathsf{A}_p$ may be viewed as the matrix representation of the **discrete boundary operator**. We will indicate the boundary operator with the symbol $\partial$.
Hence, the incidence matrix provides both a representation of the topology of the manifold and a representation of the boundary operator.

Geometrically, $p$-chains are the discrete representation of $p$-vectors: their coefficients (weights) can be used to encode lengths, areas, etc.
For instance, the $1$-chains represent lengths, while the $2$-chains represent areas and so on.

### Discrete Forms and Coboundary

**Definition 7.** A $p$-**cochain**, or discrete form, is a linear functional that maps chains to scalars. As for the chains, we can represent cochains in terms of **basic cochains**

$$c^p = \sum_i c^p(\sigma_p^i) \sigma_p^i,$$ (dec-eq-cochain-def)

where $a_i \in \mathbb{R}$ and $\sigma_p^i$ is a basic $p$-cochain. The space of $p$-cochains on a simplicial complex $K$ is denoted by $\mathcal{C}^p(K, \mathbb{R})$.

Cochains, or *discrete forms*, serve as the discrete analogue of differential forms, and in physical theories they represent discrete fields defined on the elements of a cell complex. Indeed, we know {ref}`[8] <grady2010discrete>` that differential $p$-forms are built taking the dual of the vector space of $p$-vectors and similarly the space of scalar-valued $p$-cochains is the dual of the space of scalar-valued $p$-chains.
We can represent a $p$-cochain as a $1 \times n_p$ (column) vector.

**Definition 8.** We can define a discrete analogue of **integration** as the pairing of a $p$-chain with a $p$-cochain, precisely

$$\langle\langle c^p, c_p \rangle\rangle := \sum_{i=1}^{n_p} c_p(\sigma^p_i)c^p(\sigma_p^i).$$

**Definition 9.** We define the matrix form of the **coboundary operator** $\mathsf{D}_p$ as the adjoint of the boundary operator through the pairing defined previously, i.e. by definition

$$
\langle\langle \mathsf{D}_p\mathsf{c}^{p-1}, \mathsf{c}_p \rangle\rangle = \langle\langle \mathsf{c}^{p-1}, \mathsf{A}_p\mathsf{c}_p \rangle\rangle.
$$

Hence, $\mathsf{D}_p = \mathsf{A}^T_p$.

Without using components, the coboundary is defined so as to satisfy the (discrete) **Stokes’ theorem**, *i.e.*,

$$\langle\langle d c^{p-1}, c_p \rangle\rangle = \langle\langle c^{p-1}, \partial c_p \rangle\rangle.$$ (dec-eq-discrete-stokes)

The **coboundary operator** (not in components) will be denoted by $d$.

The coboundary operator can be seen as the discrete counterpart of the exterior derivative, since if we apply the coboundary operator to a $p$-cochain we obtain a $(p+1)$-cochain.

(dec-sec-primal-dual-complexes)=
### Primal and Dual Complexes

To illustrate the necessity of a dual complex in the DEC framework, we consider an example adapted from {ref}`[4] <tonti2013mathematical>`. In the differential formulation of physical laws, operators such as the Laplacian act on functions to express relationships between physical quantities. For instance, Poisson’s equation

$$\Delta u(\mathbf{x}) + f(\mathbf{x}) = 0$$

relates the source $f$ at $\mathbf{x}$ to the Laplacian of $u$ at the same point. In DEC, the **dual complex** supplies the control volumes over which the discrete Poisson equation balances flux and sources.

Given a cell complex of dimension $n$, we can define its *dual* by associating a $p$-cell with an $(n-p)$-cell, following a specific rule. In the case of a simplicial complex, the following rules are of relevant importance, since they are the most used in applications.

- **Circumcentric (Voronoi) dual**. Voronoi cells are polygons whose sides are the axes of the edges of a primal simplicial complex.
- **Barycentric dual**. Barycentric cells are polygons obtained by connecting the barycentre of every triangle with the midpoint of the edges of the triangles.

For more details on this construction, see section 4.2 of {ref}`[4] <tonti2013mathematical>`. From now on, the circumcentric rule is used to construct the dual complex.

The dual of a cell complex $K$ is indicated as $\star K$ and a generic dual $p$-cell of $\star K$ is indicated as $\star \sigma_{(n-p)}$.

#### Orientations

Once a primal complex is defined, we have to orient it in order to compute the boundary matrices properly. To do so, we choose one of the two possible orientations, clockwise or counterclockwise, for all the $n$-cells and this choice induces an orientation for all the $p$-cells with $0 < p \leq n-1$, see, *e.g.*, Definition 2.3.5 of {ref}`[2] <hirani2003discrete>`.
Following {ref}`[2] <hirani2003discrete>`, we do not assign any orientation to points ($0$-cells), even though in {ref}`[4] <tonti2013mathematical>` points are oriented as sinks or sources.

Following this procedure, we can give an orientation to every $p$-cell of the primal complex. This induces an orientation to all the dual $p$-cells, since the primal $p$-cells and dual $(n-p)$-cells have a clear association with each other.
Precisely, following the algorithm described in Remark 2.5.1 of {ref}`[2] <hirani2003discrete>` we are able to orient all the dual $p$-cells.

We follow the previous rule to orient the primal and dual complexes.
Note that this choice is crucial: if we change the orientation rule, we will also have to modify the definition of the DEC operators (coboundary, Hodge star, etc). For example, in {ref}`[8] <grady2010discrete>` the induced orientation of the dual complex is different and consequently the definitions of some operators are slightly different.

#### Dual boundary and coboundary

We wish to define the dual boundary $\partial^{\star}$ in order to also have a dual coboundary $d^\star$ obtained by the relation

$$\langle\langle d^\star \alpha, \star \beta \rangle\rangle = \langle\langle \alpha, \partial^\star(\star \beta) \rangle\rangle.$$

We use the orientation convention of Definition 2.3 in {ref}`[9] <schulz2020convergence>`.

**Definition 10.** Let $\tau$ be an oriented primal $(n-p)$-simplex of an $n$-dimensional complex $K$, so its dual cell $\star\tau$ has dimension $p$. The **dual boundary operator** $\partial_p^\star: \mathcal{C}_p(\star K, \mathbb{R}) \rightarrow \mathcal{C}_{p-1}(\star K, \mathbb{R})$ acts on this cell by

$$\partial_p^\star(\star\tau) = (-1)^{n-p+1} \sum_{\substack{\eta \succ \tau \\ \dim\eta = n-p+1}} \star\eta.$$

Each primal coface $\eta$ in the sum is oriented so that it induces the chosen orientation on its face $\tau$. Its dual $\star\eta$ is a $(p-1)$-cell.

As we stated previously, the definition of the dual coboundary operator is straightforward now. The following result {ref}`[10] <munkres2018elements>`, {ref}`[11] <milicchio2008codimension>`, called *Poincaré duality*, gives us an explicit relation between primal coboundary and dual boundary.

**Theorem 2.** There exists a family of isomorphisms $\phi_p: \mathcal{C}^{p}(K, \mathbb{R}) \rightarrow \mathcal{C}_{n-p}(\star K, \mathbb{R})$ such that the following diagram commutes for any $p$.

$$
\begin{array}{ccc}
\mathcal{C}^{p-1}(K, \mathbb{R})   & \xrightarrow{\phi_{p-1}} &   \mathcal{C}_{n-p+1}(\star K, \mathbb{R})\\
\big\downarrow{\scriptstyle d_{p-1}} & & \big\downarrow{\scriptstyle \partial_{n-p+1}^\star }\\
\mathcal{C}^{p}(K, \mathbb{R})   & \xrightarrow{\phi_p} &   \mathcal{C}_{n-p}(\star K, \mathbb{R})\\
\end{array}
$$

The proof of the previous Theorem (see proof of Theorem 65.1 of {ref}`[10] <munkres2018elements>`) is constructive and we can see that the definition of $\phi_p$ is dependent on the orientation.

The following result is a practical consequence of the previous statements {ref}`[9] <schulz2020convergence>`, {ref}`[3] <desbrun2005discrete>`.

**Theorem 3.** Let $\mathsf{A}_p$ be the boundary matrix on primal $p$-cells of an $n$-dimensional complex, with $1 \le p \le n$. Under the orientation convention of Definition 10, the boundary matrix on dual $(n-p+1)$-cells is

$$\mathsf{A}^\star_{n-p+1} = (-1)^p (\mathsf{A}_p)^T.$$

Indeed, a primal $(p-1)$-face is dual to an $(n-p+1)$-cell. Its primal $p$-cofaces correspond to the dual $(n-p)$-cells in its boundary, and the sign from Definition 10 is $(-1)^{(p-1)+1}=(-1)^p$.

All these relations can be summarized by the following diagram, in which $\star$ is the **discrete Hodge star** (introduced formally in the next section) which allows us to pass from a primal $p$-cell to its corresponding dual $(n-p)$-cell.

$$
\begin{array}{ccc}
\mathcal{C}^p(K, \mathbb{R})   & \xrightarrow{d_p} &   \mathcal{C}^{p+1}(K, \mathbb{R})\\
\big\downarrow{\scriptstyle \star_p} & & \big\downarrow{\scriptstyle \star_{p+1}}\\
\mathcal{C}^{n-p}(\star K, \mathbb{R})   & \xleftarrow{d_{n-p-1}^\star = (-1)^{p+1}d^t_p} &   \mathcal{C}^{n-p-1}(\star K, \mathbb{R})\\
\end{array}
$$

**Example 4.** To get in touch with the relation between primal and dual coboundary, consider the following example ({ref}`Figure 3 <dec-orient>`).

```{figure} Figures/Orient.png
:name: dec-orient

**Figure 3.** Primal cell complex (grey) and its dual (blue). Primal $2$-cells are oriented counterclockwise, inducing an orientation on the 1-cells that are not shared by any 2-cell. The dual complex is oriented following the algorithm described in Remark 2.5.1 in {ref}`[2] <hirani2003discrete>`. We remark that the orientation of each oriented dual edge can be obtained by rotating the corresponding primal edge counterclockwise by $\pi/2$ {ref}`[7] <crane2025discrete>`.
```

We first orient every primal $2$-cell counterclockwise, while every primal $1$-cell inherits the orientation of the parent $2$-cell (according to Definition 2.3.5 in {ref}`[2] <hirani2003discrete>`), except $\sigma^1_4$, for which we choose an arbitrary orientation. Now we are able to orient the dual $1$ and $2$-cells *consistently* with respect to primal orientations. We follow the algorithm described in Remark 2.5.1 in {ref}`[2] <hirani2003discrete>`. To see how it works, we orient for example the dual $2$-cell $\star \sigma^0_0$ and the dual $1$-cell $\star \sigma^1_1$.

1. We have to determine whether $\star \sigma^0_0$ is oriented counterclockwise or clockwise. To do so, following {ref}`[2] <hirani2003discrete>` and his notation we have to compute

   $$
   s := \text{sgn}([c(\sigma^0_0), c(\sigma^0_1), c(\sigma^0_2)], \sigma^0_2)
   $$

   A simple computation shows that $s = 1$, thus the dual simplex $\star \sigma^0_0$ is oriented counterclockwise. Indeed, we have that $\star \sigma^0_0 = s [c(\sigma^0_0), c(\sigma^0_1), c(\sigma^0_2)] = [c(\sigma^0_0), c(\sigma^0_1), c(\sigma^0_2)]$.

2. For sure $\star \sigma_1^1 = s [c(\sigma^0_1), c(\sigma^0_2)]$, where $s = \pm 1$. According to Remark 2.5.1 of {ref}`[2] <hirani2003discrete>`, we actually have

   $$
   s = \text{sgn}([c(\sigma^0_0), c(\sigma^0_1)], \sigma^0_1) \cdot \text{sgn}([c(\sigma^0_0), c(\sigma^0_1), c(\sigma^0_2)], \sigma^0_2) = 1\cdot 1 = 1.
   $$

   Hence, $\star \sigma^1_1 = [c(\sigma^0_1), c(\sigma^0_2)]$.

This algorithm gives us an orientation of the dual complex. In this way, we can compute the primal boundary matrix $\mathsf{A}_1$ and the dual boundary matrix $\mathsf{A}^\star_2$. Following the definition of boundary, we get

$$
\mathsf{A}_1 = \begin{bmatrix}
-1 & 0 & 0 & 1 & 0\\
1 & -1 & 0 & 0 & -1\\
0 & 1 & -1 & 0 & 0\\
0 & 0 & 1 & -1 & 1\\
\end{bmatrix}, \quad
\mathsf{A}^\star_2 = \begin{bmatrix}
1 & -1 & 0& 0\\
0 & 1 & -1 & 0\\
0 & 0 & 1 & -1\\
-1 & 0 & 0 & 1\\
0 & 1 & 0 & -1\\
\end{bmatrix}.
$$

Hence, we have $\mathsf{A}^\star_2 = - \mathsf{A}^T_1$.

**The coboundary closure.** The **coboundary closure** is a critical modification to the dual 1-coboundary operator necessary for maintaining physical and mathematical consistency at domain boundaries. It is described in {ref}`[12] <mohamed2016discrete>`. While the standard dual 1-coboundary $d^* _1$ is designed to evaluate the circulation of dual 1-cochains along the boundaries of dual 2-cells (polygons), it encounters a limitation for nodes located on the physical boundary of a mesh. For these boundary nodes, the dual 2-cells are "open" because their boundaries are partially composed of primal edges. To resolve this, a supplementary boundary operator, denoted as $d_b$, is introduced to "close" these dual cells by traversing along the primal boundary edges in the direction of the dual cell's orientation. The coboundary closure ensures that discrete circulation and conservation properties are preserved across the entire computational domain.

### The Discrete Hodge Star

```{figure} Figures/hodge_star.png
:name: dec-fig-hodge-star

**Figure 4.** The action of the Hodge star.
```

The continuous Hodge star is an isomorphism between $p$-forms and $(n-p)$-forms. Similarly, in the discrete setting it is an isomorphism between primal $p$-cochains and dual $(n-p)$-cochains.

**Definition 11.** The **discrete Hodge star** is the map $\star: \mathcal{C}^p(K, \mathbb{R}) \rightarrow \mathcal{C}^{n-p}(\star K, \mathbb{R})$ defined by the following relation: for any $p$-cochain $c^p$ and $p$-simplex $\sigma_p$

$$
\frac{1}{|\sigma_p|} \langle\langle c^p, \sigma_p \rangle\rangle = \frac{1}{|\star \sigma_p|} \langle\langle \star c^p, \star\sigma_p \rangle\rangle,
$$

where $\star\sigma_p$ is the (only) dual $(n-p)$-simplex corresponding to $\sigma_p$, and $|\sigma_p|$ (respectively $|\star\sigma_p|$) is the volume of the primal $p$-simplex (respectively dual $(n-p)$-simplex).

As in the continuous theory, the following relation holds {ref}`[6] <desbrun2006forms>`:

$$\star_p \star_{n-p} = (-1)^{p(n-p)} \text{Id},$$

where, with a slight abuse of notation, we use the symbol $\star$ both for the Hodge star and its inverse. In {ref}`Figure 4 <dec-fig-hodge-star>` (inspired by the first figure of Section 4.8.4 in {ref}`[7] <crane2025discrete>`) we show graphically the action of this map in some simple cases.

We can now easily translate the definition of the $L^2$ inner product in the discrete setting.

**Definition 12.** Let $c_1^p, c^p_2 \in \mathcal{C}^p(K, \mathbb{R})$, their **discrete $L^2$ inner product** is defined as

$$
\langle c_1^p, c_2^{p} \rangle := \sum_{\sigma^p \in K} \langle\langle c_1^p, \sigma^p \rangle\rangle \langle\langle \star c_2^{p}, \star \sigma^p \rangle\rangle
$$ (dec-innprod)

In matrix-vector form the previous definition becomes

$$\mathsf{c}^T_1 \mathsf{S} \mathsf{c}_2.$$

In the same fashion, it is possible to define the discrete $L^2$ inner product for dual $p$-cochains.

In {ref}`[3] <desbrun2005discrete>` the discrete $L^2$ inner product of $c_1^p, c^p_2 \in \mathcal{C}^p(K, \mathbb{R})$ is defined as

$$
\langle c_1^p, c_2^{p} \rangle := \sum_{\sigma^p \in K} \frac{|V_{\sigma^p}|}{|\sigma^p||\star \sigma^p|} \langle\langle c_1^p, \sigma^p \rangle\rangle \langle\langle \star c_2^{p}, \star \sigma^p \rangle\rangle = \frac{1}{n} \sum_{\sigma^p \in K} \langle\langle c_1^p, \sigma^p \rangle\rangle \langle\langle \star c_2^{p}, \star \sigma^p \rangle\rangle,
$$

which becomes in matrix-vector form

$$\frac{1}{n}\mathsf{c}^T_1 \mathsf{S} \mathsf{c}_2.$$

We prefer to define the discrete inner product as in {eq}`dec-innprod`. For surfaces, de Goes et al. describe how the inner product matrix maps a primal cochain to its dual Hodge star in §2.2 of {ref}`[13] <de2016subdivision>`. In other words, the second definition is not consistent with our definition of the Hodge star since, for $n \neq 1$, $\frac{1}{n} \mathsf{S} \neq \mathsf{S}$.

### The Discrete Laplace-de Rham Operator

To define the discrete version of the Laplace-de Rham Operator we need the concept of discrete codifferential, following the derivation obtained in the continuous setting.

**Definition 13.** The **discrete codifferential operator** $\delta_p$ maps *primal* $p$-cochains into *primal* $(p-1)$-cochains via a mapping into the *dual* complex and is defined as

$$\delta_p := (-1)^{n(p-1) + 1} \star d^\star_{n-p} \star.$$

Moreover, by definition $\delta_0 \equiv 0$.

In the previous definition, we write $\star$ both for primal to dual map and dual to primal map. The definition above is obtained by requiring that, for any $\alpha \in \mathcal{C}^{p-1}(K, \mathbb{R}), \beta \in \mathcal{C}^{p}(K, \mathbb{R})$

$$\langle d\alpha, \beta  \rangle = \langle \alpha, \delta \beta \rangle.$$

We can define similarly the discrete dual codifferential operator as a map from dual $p$-cochains to dual $(p-1)$-cochains as follows. We require that for any $\alpha \in \mathcal{C}^{p-1}(\star K, \mathbb{R}), \beta \in \mathcal{C}^{p}(\star K, \mathbb{R})$

$$\langle d^*\alpha, \beta  \rangle = \langle \alpha, \delta^* \beta \rangle.$$

Performing all the computations and exploiting the previous equation we finally get

$$\delta^*_p := (-1)^{p(n+1-p)} \star d_{n-p} \star.$$

**Definition 14.** The **discrete Laplace-de Rham Operator** is defined as

$$\Delta := d\delta + \delta d.$$

### de Rham Maps and Discrete Flat Operators

The de Rham maps establish a connection between smooth differential forms and cochains. These maps encode how continuous geometric and physical quantities, such as fields or fluxes, can be integrated over simplices in a simplicial complex.

In the following, let $M$ be a smooth triangulable $n$-manifold and $K$ be a simplicial complex homeomorphic to $M$, as in {ref}`[2] <hirani2003discrete>`. In the following, $\Lambda^p(M)$ is the space of continuous $p$-formsss on $M$.

**Definition 15.** The **de Rham map** is the map $\mathcal{R}^p: \Lambda^p(M) \rightarrow \mathcal{C}^p(K, \mathbb{R})$ defined as

$$\langle\langle \mathcal{R}^p(\omega), c_p \rangle\rangle := \sum_i a_i \int_{\sigma^p_i} \omega,$$

where $c_p = \sum_i a_i \sigma^p_i$ is a generic $p$-chain. The definition of the **dual de Rham map** is analogous.

This definition associates to each smooth differential form a discrete cochain by integrating the form over simplices. In this way, continuous geometric data are transferred into an algebraic setting where they act linearly on chains, providing a natural link between differential and discrete forms.

To connect discrete data with continuous geometric structures, interpolation operators are used to reconstruct smooth fields from discrete differential forms.

**Definition 16.** A **primal interpolation** is a function $\mathcal{I}^1: \mathcal{C}^0(K, \mathbb{R}) \rightarrow \Lambda^1(M)$ and similarly a **dual interpolation** is a function $\mathcal{I}^{\star 1}: \mathcal{C}^0(\star K, \mathbb{R}) \rightarrow \Lambda^1(M)$.

**Definition 17.** Given a primal interpolation function $\mathcal{I}^1$, we define the **discrete primal 1-flat** $\flat_1$ as the function $\flat_1: \mathcal{C}^0(K, \mathbb{R}) \rightarrow \mathcal{C}^1(K, \mathbb{R})$ such that

$$\flat_1(c^0) := \mathcal{R}^1(\mathcal{I}^1(c^0)).$$

The definition of the **discrete dual 1-flat** is analogous.

The idea of this definition comes from {ref}`[2] <hirani2003discrete>` and {ref}`[14] <boom2022geometric>`, the difference being that we explicitly separate the contribution of interpolation from the process of integration. We remark that in this definition we are identifying primal/dual $0$-cochains and discrete (one-dimensional) vector fields[^1], so that the discrete $1$-flat can be identified as a map between discrete fields and forms (as in the continuous framework).

(dec-ex-flat-example)=
**Example 5 (Some flat operators in 1D).** Consider a 1-simplicial complex $K$ with $m+1$ vertices and $m$ edges. An example with $m=4$ is provided in {ref}`Figure 5 <dec-fig-1-simpl-compl-example>`. Let $\{\sigma^0_0, \dots, \sigma^0_m\}$ and $\{\sigma^1_0, \dots, \sigma^1_{m-1}\}$ be, respectively, the sets of vertices and edges of $K$.

```{figure} Figures/1_simpl_comp.png
:name: dec-fig-1-simpl-compl-example

**Figure 5.** An example for $m=4$ of the 1-simplicial complex considered in {ref}`Example 5 <dec-ex-flat-example>`.
```

Note that in this case, the manifold $M$ can be defined as an open (continuous) interval containing the 1-simplicial complex $K$[^2]. To keep the notation concise, in this context we will use the same notation for the 0-simplices and their one-dimensional coordinates.

**Parabolic flat.** Let $x_i$ be the coordinate of vertex $\sigma_i^0$, and let $c_i=c^0(\sigma_i^0)$ be its cochain value as in {eq}`dec-eq-cochain-def`. On the edge $\sigma_i^1$ oriented from $x_i$ to $x_{i+1}$, the interpolated one-form is

$$
\mathcal{I}^1(c^0) = \left(c_i + \frac{c_{i+1}-c_i}{x_{i+1}-x_i}(x-x_i)\right)\,\mathrm{d}x.
$$

Integrating along the oriented edge gives

$$
\begin{aligned}
\flat^1_{\text{par}}(c^0)(\sigma_i^1)
&= \int_{x_i}^{x_{i+1}} \left(c_i + \frac{c_{i+1}-c_i}{x_{i+1}-x_i}(x-x_i)\right)\,\mathrm{d}x \\
&= \frac{c_i+c_{i+1}}{2}(x_{i+1}-x_i).
\end{aligned}
$$

**Downwind flat.** We define for $x \in (\sigma_{i}^0, \sigma_{i+1}^0),$

$$\mathcal{I}^1(c^0) := c^0(\sigma^{i+1}_0) dx,$$

which gives

$$
\flat^1_{\text{dow}}(c^0)(\sigma^i_1)= \int_{\sigma^1_i} \mathcal{I}^1(c^0) = c^0(\sigma^{i+1}_0)(\sigma_{i+1}^0 - \sigma_{i}^0).
$$

**Upwind flat.** Similarly, we define for $x \in (\sigma_{i}^0, \sigma_{i+1}^0),$

$$\mathcal{I}^1(c^0) := c^0(\sigma^{i}_0) dx,$$

which gives

$$
\flat^1_{\text{upw}}(c^0)(\sigma^i_1)= \int_{\sigma^1_i} \mathcal{I}^1(c^0) = c^0(\sigma^{i}_0)(\sigma_{i+1}^0 - \sigma_{i}^0).
$$

### Vector-Valued Cochains

Until now, greater attention was given to the discrete counterpart of scalar differential forms. However, in the continuous setting we frequently face cases where we have to manipulate vector and tensor fields. Thus, we need to translate this framework properly in the discrete scenario.
In other words, a generalization of the definition of cochain is needed.

**Definition 18.** A **vector-valued $p$-cochain** is the group of linear functions from $\mathcal{C}_p(K, \mathbb{R})$ to a vector space $V$ and it is indicated as $\mathcal{C}^p(K, V)$. In the same fashion, let Lin be the vector space of tensors. A **tensor-valued $p$-cochain** is the group of linear functions from $\mathcal{C}_p(K, \mathbb{R})$ to Lin and it is indicated as $\mathcal{C}^p(K, \text{Lin})$.

Any vector-valued $p$-cochain can be written as a linear combination (with vector coefficients!) of basic $p$-cochains, *i.e.*, we can write a generic vector-valued $p$-cochain as

$$\mathbf{c}^p = \sum_i \mathbf{c}^p(\sigma_p^i)\sigma_p^i,$$

where each $\mathbf{c}^p(\sigma_p^i) \in \mathcal{V}$.

Reasoning in components, let $\{\mathbf{e}_1, \dots, \mathbf{e}_n\}$ be a basis of a vector space $V$. A vector-valued $p$-cochain $\mathbf{c}^p$ maps a $p$-chain $c_p$ into a vector $\mathbf{c}^p(c_p) = \mathbf{c}^p_i \mathbf{e}_i$. Note that $\mathbf{c}^p_i$ is a linear map from $p$-chains to scalars, i.e. a scalar-valued $p$-cochain!
An analogous analysis can be done for tensor-valued cochains.

Notice that all the discrete theory developed so far should be properly extended in this case. Some operations are straightforward to extend (*e.g.*, the inner product), but for others an extended differential theory is needed.
For example, the coboundary of vector-valued cochains can be seen as the discrete version of the exterior covariant derivative {ref}`[15] <berwick2021discrete>`.
Since not all the operators will be of our interest for vector-valued cochains, we are not going to present their formal extension here. For further information, we refer the reader to {ref}`[15] <berwick2021discrete>`.

**Coboundary of a Vector-Valued Cochain.** We use the trivial vector bundle with fiber $V$ and choose the trivial connection in its product frame. In this frame the coboundary acts componentwise. If $\mathbf{c}^p = \sum_i \mathbf{c}^p(\sigma^i_p)  \sigma^i_p$ is a vector-valued $p$-cochain and $d$ is the usual coboundary operator for scalar-valued cochains, then

$$d \mathbf{c}^p := \sum_i \mathbf{c}^p(\sigma^i_p) d \sigma^p_i.$$ (dec-cobvec)

Geometrically, we are adding up the contributions of basic $p$-cochains to obtain a $(p+1)$-cochain. On the contrary, we also want to preserve the relationship between the continuous and discrete settings, in the sense that vector-valued cochains should be the discrete counterpart of vector-valued differential forms.

For a general discrete connection, Berwick-Evans et al. {ref}`[15] <berwick2021discrete>` define the exterior covariant derivative $d_\nabla$ by

$$
\langle d_\nabla \alpha, [0,\dots, k] \rangle_0 := U_{01}\langle \alpha, [1,\dots,k] \rangle_1 + \sum_{i=1}^k (-1)^i \langle \alpha, [0, \dots, \hat{i}, \dots, k] \rangle_0,
$$

where $\sigma^k = [0,\dots,k]$ is an ordered $k$-simplex, the subscripts label the vertex fibers, and $U_{01}: \mathcal{V}_1 \rightarrow \mathcal{V}_0$ transports a vector from vertex $1$ to vertex $0$. In the chosen frame, the trivial connection gives $U_{ij} = \mathrm{id}_V$ on every oriented edge. We can therefore omit the fiber subscripts and obtain

$$
\begin{aligned}
\langle d_\nabla \alpha, [0,\dots, k] \rangle &:= \langle \alpha, [1,\dots,k] \rangle + \sum_{i=1}^k (-1)^i \langle \alpha, [0, \dots, \hat{i}, \dots, k] \rangle\\
& = \langle \alpha, \sum^k_{i=0} (-1)^i [0, \dots, \hat{i}, \dots, k] \rangle\\
&= \langle \alpha, \partial \sigma^k \rangle,
\end{aligned}
$$

thus $d_\nabla$ is the adjoint with respect to chain-cochain pairing of the boundary operator. Since also the coboundary operator defined in {eq}`dec-cobvec` satisfies this property, they must coincide.

(hirani-flat-operators)=
### Hirani’s Flats

We report here some of the discrete flat operators defined in {ref}`[2] <hirani2003discrete>` for vector-valued cochains. In the following, $\sigma_k \succ \sigma_l$ is the set of all the $k$-simplices in which the $l$-simplex $\sigma_l$ belongs to (for more details, see {ref}`[2] <hirani2003discrete>`).

**Definition 19.** Let $c^0$ be a dual $0$-cochain. We define the **DPD flat** $\flat_{\text{DPD}}: \mathcal{C}^0(\star K, \mathbb{R}) \rightarrow \mathcal{C}^1(\star K, \mathbb{R})$ as

$$
\flat_{\text{DPD}}(c^0)(\star \sigma_{n-1}) := \sum_{\sigma_n \succ \sigma_{n-1}} c(\star \sigma_n) \cdot (\star \sigma_{n-1} \cap \sigma_n),
$$

where $(\star \sigma_{n-1} \cap \sigma_n)$ is the portion of the vector $\star \sigma_{n-1}$ in $\sigma_n$.

**Definition 20.** Let $c^0$ be a dual $0$-cochain. We define the **DPP flat** $\flat_{\text{DPP}}: \mathcal{C}^0(\star K, \mathbb{R}) \rightarrow \mathcal{C}^1( K, \mathbb{R})$ as

$$
\flat_{\text{DPP}}(c^0)(\sigma_{1}) := \sum_{\sigma_n \succ \sigma_1} \frac{|\star \sigma_1 \cap \sigma_n|}{|\star \sigma_1|} c^0(\star \sigma_n) \cdot \vec{\sigma}_1,
$$

where $\vec{\sigma}_1$ is the vector corresponding to $\sigma_1$ with the inherited direction and orientation.

**Definition 21.** Let $c^0$ be a primal $0$-cochain. We define the **PDP flat** $\flat_{\text{PDP}}: \mathcal{C}^0(K, \mathbb{R}) \rightarrow \mathcal{C}^1( K, \mathbb{R})$ as

$$\flat_{\text{PDP}}(c^0)(\sigma_{1}) := \frac{c(\sigma^0_0) + c(\sigma^1_0)}{2} \cdot \vec{\sigma}_1,$$

where $\sigma^0_0$ and $\sigma^1_0$ are the nodes belonging to $\sigma_1$.

(dec-sec-dec-examples)=
## Application of DEC to Computational Physics: Examples

This section presents a series of examples demonstrating the application of DEC to classical problems in computational physics. We showcase how DEC provides a powerful and flexible framework for building the governing equations of several physical systems on discrete manifolds.

### 2D Poisson Equation

Here, we derive the stationary diffusion equation with source term (*i.e.*, the *Poisson Equation*) using the tools of discrete calculus seen in the previous sections. We remark that our formulation is inherently discrete, *i.e.* we *do not* discretize the continuous Poisson equation.

In 2D, let us consider a primal 2-complex consisting of $n$ vertices. We assign an orientation of the primal complex and the dual complex as described in {ref}`Primal and Dual Complexes <dec-sec-primal-dual-complexes>`. In particular, we orient every primal $2$-cell counterclockwise and we find, by applying the algorithm of Remark 2.5.1 in {ref}`[2] <hirani2003discrete>`, that the dual $2$-cells are also oriented counterclockwise. A portion of an example of the 2D simplicial complex is represented in {ref}`Figure 6 <dec-fig-diffusion-complex>`.

```{figure} Figures/DIffusionDual.png
:name: dec-fig-diffusion-complex

**Figure 6.** A portion of the 2D simplicial cell complex considered (light blue) and its *circumcentric* dual (red).
```

We represent the diffusing quantity as a primal (scalar-valued) $0$-cochain denoted by the symbol $u$. Applying the coboundary operator $d_0$ we get a primal scalar-valued $1$-cochain $d_0 u$ in which the scalars attached to every basic $1$-cochain are the discrete equivalent of the gradient of the continuous scalar field integrated along the edge.
To pass from a circulation to a flux across the edges, we apply the Hodge star operator $\star_1$, which provides a scalar-valued dual $1$-cochain $\star_1 d_0 u$. Then, using a linear and isotropic constitutive equation to relate the diffusive flux $h$ to $\star_1 \, d_0 u$, we write

$$h = - k \star_1 d_0 u,$$

where $k$ is a (constant) material parameter (conductivity/diffusivity). Since the dual $2$-cells are oriented counterclockwise, following {ref}`[4] <tonti2013mathematical>` the positive orientation for $h$ describes the flux *leaving* any dual $2$-cell.

To obtain the *net* flux *entering* any dual $2$-cell we have to add up the contributions along its boundary using the dual coboundary operator $d^\star$ $(= -d^t_0$, see {ref}`Primal and Dual Complexes <dec-sec-primal-dual-complexes>`) and then change the sign of the result. If $f$ is a known dual $2$-cochain which describes the external sources of the dual $2$-cells, the balance equation reads

$$-d^\star h + f = 0.$$

Substituting the flux law and the dual coboundary into this balance gives

$$-k \, d^t_0 (\, \star_1 d_0 u) + f = 0.$$ (dec-withoutlap)

To recover the formulation of diffusion equation with discrete Laplacian, recall that

$$\Delta := \delta d + d\delta.$$

Since $u$ is a $0$-cochain, $d \delta u = 0$ by definition of $\delta$. Moreover, since $\delta_1 = - \star d^\star \star$, applying the (inverse of) Hodge star operator (we again write $\star$ both for primal to dual map and dual to primal map) to {eq}`dec-withoutlap` we get

$$-k \Delta u + \tilde{f} = 0,$$

where $\tilde{f} := \star f$. Since the Laplacian acting on fields $\nabla^2$ is minus the Laplacian on forms (see {ref}`[16] <frankel2011geometry>`), the last equation is the discrete analogue of the Poisson equation $k\nabla ^ 2 u + \tilde{f} = 0$ (where $u$ and $\tilde{f}$ are scalar fields).

In the continuous setting, one can show {ref}`[17] <evans2010partial>` that the Poisson equation arises as the stationarity condition of the Dirichlet functional, which comprises two terms: the first is the $L^2$ norm of the gradient of the unknown field, and the second is the $L^2$ inner product between the unknown field and the source term. For the discrete Dirichlet energy below, we divide the balance equation by the constant conductivity $k$, scaling the conductivity to $1$. The unknown $u$ and the normalized source, denoted here by $f = \tilde{f}/k$, are primal scalar-valued $0$-cochains.

$$
\mathcal{E}_{\text{p}}(u) := \frac{1}{2} \langle du, du \rangle - \langle u, f \rangle = \frac{1}{2} \langle \delta du, u \rangle - \langle u, f \rangle.
$$ (dec-eq-discdirichlet)

Here, $du$ is the coboundary of $u$, a primal scalar-valued 1-cochain whose entries correspond to the integral of the continuous gradient field along the mesh edges. Consequently, each term in {eq}`dec-eq-discdirichlet` preserves the same physical and geometric interpretation as in the continuous formulation.

### Euler's Elastica

In the following, $\mathcal{I} = [0,L]\subset \mathbb{R}$ is a one-dimensional interval that represents the coordinates of the points of the longitudinal axis of the rod in its undeformed, straight configuration, $L$ is the length of the rod, $u(\sigma)$ is the angle formed by the tangent to the axis of the rod and the horizontal direction at the dimensionless arc-length $\sigma := s/L$.
For a rod of constant cross section subject to a vertical end-load at the right end and clamped at the left end, the boundary-value problem for the (dimensionless) continuous Euler elastica equation reads {ref}`[18] <audoly2010elasticity>`

$$
\frac{\textrm{d}^2 u}{\textrm{d}\sigma^2} + f \cos u = 0  \quad \text{in } [0,1], \quad u(0) = 0, \quad \frac{\textrm{d}u}{\textrm{d}\sigma}(1) = 0.
$$ (dec-contelastica)

In {eq}`dec-contelastica`, $f = PL^2/B$ is the dimensionless load parameter, where $P<0$ is the vertical component of the load applied at the right end and $B$ is the *bending stiffness* of the rod.
The variational formulation of {eq}`dec-contelastica` is

$$
\min_{u}\ \frac{1}{2}\int_{0}^1 \left(\frac{\textrm{d}u}{\textrm{d}\sigma}\right)^2\,\textrm{d}\sigma - \int_{0}^1 f \sin u  \,\textrm{d}\sigma ,\quad u (0) = 0.
$$ (dec-contelasticaenergy)

To derive the discrete version of {eq}`dec-contelastica` and {eq}`dec-contelasticaenergy`, consider a $1$-simplicial complex representing a discrete rod. The discrete elastica energy can be formulated as

$$\mathcal{E}_{\text{el}}(u) := \frac{1}{2} \langle k, \star d^\star u \rangle - \langle f\mathbb{1}, \sin u  \rangle,$$ (dec-eq-discelasticaenergy)

where $\mathbb{1}$ is the dual one $0$-cochain, $k := \mathbb{1}_{\text{int}} \odot \star d^\star u$ is the primal $0$-cochain that encodes the (discrete) curvatures on the nodes and $\mathbb{1}_{\text{int}}$ is the primal $0$-cochain that is identically $1$ on the interior and $0$ on the boundary nodes.
We can rewrite {eq}`dec-eq-discelasticaenergy` as

$$
\begin{aligned}
\mathcal{E}_{\text{el}}(u) &= \frac{1}{2} \langle \star (\mathbb{1}_{\text{int}} \odot \star d^\star u), d^\star u \rangle - \langle f\mathbb{1}, \sin u  \rangle\\
&= \frac{1}{2} \langle \delta^\star \star (\mathbb{1}_{\text{int}} \odot \star d^\star u), u \rangle - \langle f\mathbb{1}, \sin u  \rangle\\
&= \frac{1}{2} \langle \delta^\star\star k, u \rangle - \langle f\mathbb{1}, \sin u  \rangle,
\end{aligned}
$$

Computing the first variation of the discrete functional we get

$$\delta^\star \star k - f\cos(u) = 0,$$

which is equivalent, using the definition of the codifferential, to

$$-\star d k - f\cos(u) = 0.$$ (dec-discelastica)

### 2D Linear Elasticity

Let $K$ be a $2$-simplicial complex, $\hat{\mathbf{e}}_i$ be the Cartesian coordinate frame, ${\mathbf{e}}_i$ be the reference local basis of a given $2$-simplex and ${\mathbf{e}'}_i$ be the local basis of the deformed $2$-simplex. The contravariant bases are indicated with upper indexing. Denoting with $\mathbf{F}$ the deformation gradient of a given $2$-simplex we have[^3]

$$\mathbf{F} = {\mathbf{e}'}_i \otimes {\mathbf{e}}^i.$$ (dec-eq-defgrad)

Indeed, for any $k$ we have

$$
\mathbf{F} \mathbf{e}_k = ({\mathbf{e}'}_i \otimes {\mathbf{e}}^i) \mathbf{e}_k = {\mathbf{e}'}_i ({\mathbf{e}}^i \cdot {\mathbf{e}}_k) = {\mathbf{e}'}_k.
$$

Now recall that

$$
{\mathbf{e}'}_i = ({\mathbf{e}'}_i)_j \hat{\mathbf{e}}_j, \quad {\mathbf{e}}_k = ({\mathbf{e}'}_k)_l \hat{\mathbf{e}}_l, \quad \mathbf{e}^i = \mathbf{g}^{ik}_R \mathbf{e}_k,
$$

where $\mathbf{g}^{ik}_R := \mathbf{e}^i \cdot \mathbf{e}^k$. Putting everything together in {eq}`dec-eq-defgrad` we get

$$
\mathbf{F} = ({\mathbf{e}'}_i)_j \hat{\mathbf{e}}_j \otimes \mathbf{g}^{ik}_R ({\mathbf{e}}_k)_l \hat{\mathbf{e}}_l = ({\mathbf{e}'}_i)_j \mathbf{g}^{ik}_R ({\mathbf{e}}_k)_l \hat{\mathbf{e}}_j \otimes \hat{\mathbf{e}}_l.
$$

In particular, in matrix notation we have

$$\mathsf{F} = (\mathsf{A}')^T \mathsf{g}_R\mathsf{A},$$

where $\mathsf{A}$ (resp. $\mathsf{A}'$) is the matrix whose $i$-th row is the $i$-th basis vector ${\mathbf{e}}_i$ (resp. ${\mathbf{e}'}_i$).
Thus, we may represent the deformation gradient $\mathbf{F}$ as a dual (tensor-valued) zero-cochain. Now, we define the 2D infinitesimal strain measure as the following dual zero-cochain

$$\mathbf{E} := \frac{1}{2} (\mathbf{F} + \mathbf{F}^T) - \mathbf{I},$$ (dec-eq-strain)

where $\mathbf{I}$ is the identity dual zero-cochain.
By applying the constitutive equation for linearly elastic isotropic bodies, we can compute the dimensionless stress as a dual zero-cochain

$$\mathbf{S} := 2 \mathbf{E} + \frac{\lambda}{\mu} \text{tr}(\mathbf{E})\mathbf{I},$$

where $(\mu,\lambda)$ are the Lamé moduli. Note that when computing the stress cochain $\mathbf{S}$ we are multiplying (coefficient-wise) a scalar-valued ($\text{tr}(\mathbf{E})$) and a tensor-valued ($\mathbf{I}$) cochain.

In the case of zero body forces and Dirichlet boundary conditions, we easily derive the potential energy as

$$\mathcal{E}_{\text{LE}} := \frac{1}{2}\langle \mathbf{S}, \mathbf{E} \rangle.$$ (dec-eq-en-le-zero-bf)

In case of non-zero body forces, {eq}`dec-eq-en-le-zero-bf` becomes

$$\mathcal{E}_{\text{LE}} := \frac{1}{2}\langle \mathbf{S}, \mathbf{E} \rangle - \langle \mathbf{u}, \mathbf{f} \rangle,$$

where $\mathbf{u}$ and $\mathbf{f}$ are the primal vector-valued zero cochains representing, respectively, the dimensionless displacements of the primal nodes and the body force at each primal node.

(dec-sec-dec-fv)=
### Burgers equation

Finite Volume (FV) schemes and DEC share a deep structural connection, as both rely on integral formulations of conservation laws over discrete domains. In FV methods, fluxes are computed across control volume interfaces to ensure local conservation. DEC, on the other hand, provides a coordinate-free framework for discretizing differential forms, naturally encoding fluxes through discrete Stokes’ theorem. This correspondence reveals that many FV schemes can be interpreted as specific realizations of DEC, highlighting their common geometric and conservation principles. In this section, we show this link through an illustrative example, the Burgers equation, which is closely related to first-order traffic flow models.

In the continuous setting, the general form of the one-dimensional Burgers equation, also called the *viscous Burgers equation*, reads

$$u_t = - uu_x + \nu u_{xx},$$ (dec-eq-viscidburgers)

where $u(x,t)$ is the fluid velocity at $(x,t)$ and $\nu$ is the viscosity of the fluid. The *inviscid Burgers equation* is obtained by setting $\nu = 0$ and it is a prototype for conservation equations that can develop *shocks*

$$u_t = -(u^2/2)_x.$$

In the discrete setting, a $1$-simplicial complex models the space, while the time interval is uniformly discretized with step size $\Delta_t$.
The unknown $U_i^n$ is the average velocity on primal edge $i$ at time $t=n\Delta_t$. It is stored at the corresponding dual vertex, so $U^n$ is a dual $0$-cochain. The flux $F$ is a primal $0$-cochain such that

$$F^n_{i - 1/2} := f(U^n_{i-1}, U^n_i),$$

where $f$ is some numerical flux function (as in the Finite Volume Method schemes). The forward Euler method is chosen to treat the term $u_t$.
The discrete version of the Burgers equation reads in general

$$U^{n+1}_i = U^n_i + \Delta_t(\star dF^n)_i.$$

The choice of the numerical flux function leads to different numerical schemes. For the viscous Burgers equation, a popular choice is the *parabolic scheme*, i.e.

$$F^n := \star \flat^1_{\text{par}}(-(U^n)^2/2) + \nu \star d U^n,$$

where $\flat^1_{\text{par}} = \mathcal{R}^{\star 0}(I^1_{\text{par}})$ is the one defined in {ref}`Example 5 <dec-ex-flat-example>`.
Explicitly,

$$f(U^n_{i-1}, U^n_i) = -\frac{(U^n_{i-1})^2 + (U^n_{i})^2}{4} + \nu \frac{U^n_{i} - U^n_{i-1}}{|\star \sigma_{0,i}|}.$$

The parabolic scheme in DEC formulation is equivalent to the Finite Difference Method where the nodes are the dual $0$-simplices of the complex.
For the inviscid Burgers equation with nonnegative velocities, the *upwind scheme* uses the state to the left of the interface,

$$F^n := \star \flat^1_{\text{upw}}(-(U^n)^2/2),$$

where $\flat^1_{\text{upw}} = \mathcal{R}^{\star 0}(I^1_{\text{up}})$ and $I_{\text{upw}}$ is the constant interpolation defined in {ref}`Example 5 <dec-ex-flat-example>`. Explicitly,

$$f(U^n_{i-1}, U^n_i) = -(U^n_{i-1})^2/2.$$

Finally, notice that the dimensionless Burgers equation is obtained by defining the (dimensionless) variables

$$\hat{x} := \frac{x}{L}, \quad \hat{t} := \frac{t}{T}, \quad \hat{u} := \frac{u}{U},$$

where $L$ is a characteristic length, $U$ is a characteristic velocity and $T := L/U$. It reads

$$\hat{u}_{\hat{t}} = - \hat{u}\hat{u}_{\hat{x}} + \hat{\nu} \hat{u}_{\hat{x}\hat{x}},$$

where $\hat{\nu} := \nu/{LU}$.

(dec-burgers-wedge-fluxes)=
#### Centered and upwind fluxes from the wedge product and coboundary

At a fixed time step, consider an interior primal vertex $v$ and its dual edge $e=[L,R]$, oriented from the left cell center to the right. Let $X$ be the dual $0$-cochain of cell-center coordinates, so $(dX)(e)=X_R-X_L=\ell_e$ is the distance between the centers. Write $\widehat q_v$ for the rightward advective flux. With the sign convention above, the total flux in the time update is $F_v=-\widehat q_v+\nu(\star dU)_v$, where $(\star dU)_v=(U_R-U_L)/\ell_e$.

**Centered flux.** Form the dual $0$-cochain $Q=\tfrac12(U\wedge U)$. The wedge of two $0$-cochains multiplies their values pointwise, so $Q_L=U_L^2/2$ and $Q_R=U_R^2/2$. The wedge of a $0$-cochain with a $1$-cochain averages the endpoint values and multiplies by the edge integral. Applying it to $Q$ and $dX$ gives

$$
(Q\wedge dX)(e)=\frac{Q_L+Q_R}{2}\,\ell_e.
$$

The Hodge star maps this dual $1$-cochain to the primal vertex $v$ and divides by $\ell_e$. The resulting centered flux is the average of the two physical fluxes,

$$
\widehat q_{\mathrm{cen},v}=[\star(Q\wedge dX)]_v
=\frac{Q_L+Q_R}{2}=\frac{U_L^2+U_R^2}{4}.
$$

**Upwind flux.** The coboundary measures the oriented jump $(dQ)(e)=Q_R-Q_L$. For nonnegative velocities, subtracting half the jump from the centered flux selects the upstream (left) state,

$$
\widehat q_{\mathrm{up},v}
=[\star(Q\wedge dX)]_v-\frac{\ell_e}{2}(\star dQ)_v
=\frac{Q_L+Q_R}{2}-\frac{Q_R-Q_L}{2}=\frac{U_L^2}{2}.
$$

For nonpositive velocities, adding half the jump selects $Q_R$. For velocities of either sign, split $Q=Q^++Q^-$ with $Q^+(u)=\tfrac12\max(u,0)^2$ and $Q^-(u)=\tfrac12\min(u,0)^2$. Subtract half the jump of $Q^+$ and add half the jump of $Q^-$ to the centered flux. This yields the Engquist–Osher flux {ref}`[19] <engquist1981one>`,

$$
\widehat q_{\mathrm{EO},v}
=[\star(Q\wedge dX)]_v-\frac{\ell_e}{2}[\star d(Q^+-Q^-)]_v
=Q^+(U_L)+Q^-(U_R).
$$

Each choice gives one flux $F_v$ shared by the two neighboring primal edges. In the update $U^{n+1}=U^n+\Delta_t\,\star dF^n$, the primal coboundary takes the right endpoint flux minus the left on each cell, and the Hodge star divides by the cell length.

[^1]: For a formal definition of a discrete vector field, see Definitions 5.1.1 and 5.1.2 in {ref}`[2] <hirani2003discrete>`.

[^2]: To be precise, this is not rigorous: we are going to define interpolation functions that return forms which are differentiable in the interior of each $1$-simplex.

[^3]: We adopt Einstein notation for brevity.

## References

(abraham1988manifolds)=
**[1]** R. Abraham, J. E. Marsden, T. Ratiu. *Manifolds, Tensor Analysis, and Applications*. 2nd ed., Applied Mathematical Sciences 75, Springer, 1988. [Publisher](https://doi.org/10.1007/978-1-4612-1029-0)

(hirani2003discrete)=
**[2]** A. N. Hirani. *Discrete Exterior Calculus*. PhD thesis, California Institute of Technology, 2003. [Thesis](https://hirani.web.illinois.edu/papers/Hirani2003_PhD_Caltech.pdf)

(desbrun2005discrete)=
**[3]** Mathieu Desbrun, Anil N. Hirani, Melvin Leok, Jerrold E. Marsden. *Discrete Exterior Calculus*. arXiv preprint math/0508341, 2005.

(tonti2013mathematical)=
**[4]** Enzo Tonti. *The Mathematical Structure of Classical and Relativistic Physics: A General Classification Diagram*. Birkhäuser, 2013. [Publisher](https://doi.org/10.1007/978-1-4614-7422-7)

(griebel2017upwind)=
**[5]** Michael Griebel, Christian Rieger, Alexander Schier. “Upwind Schemes for Scalar Advection-Dominated Problems in the Discrete Exterior Calculus.” In *Transport Processes at Fluidic Interfaces*, pp. 145–175, Springer, 2017. [Chapter](https://doi.org/10.1007/978-3-319-56602-3_6)

(desbrun2006forms)=
**[6]** Mathieu Desbrun, Eva Kanso, Yiying Tong. “Discrete Differential Forms for Computational Modeling.” In *Discrete Differential Geometry: An Applied Introduction*, SIGGRAPH 2006 course notes, ch. 7, pp. 39–54. [Course notes](https://ddg.cs.columbia.edu/SIGGRAPH06/DDGCourse2006.pdf)

(crane2025discrete)=
**[7]** Keenan Crane. *Discrete Differential Geometry: An Applied Introduction*. Carnegie Mellon University course notes, 2025 revision. [Course notes](https://www.cs.cmu.edu/~kmcrane/Projects/DDG/paper.pdf)

(grady2010discrete)=
**[8]** L. J. Grady, J. R. Polimeni. *Discrete Calculus: Applied Analysis on Graphs for Computational Science*. Springer, 2010. [Publisher](https://doi.org/10.1007/978-1-84996-290-2)

(schulz2020convergence)=
**[9]** Erick Schulz, Gantumur Tsogtgerel. *Convergence of Discrete Exterior Calculus Approximations for Poisson Problems*. Discrete & Computational Geometry, 63, 346–376, 2020.

(munkres2018elements)=
**[10]** James R. Munkres. *Elements of algebraic topology*. CRC Press, 2018.

(milicchio2008codimension)=
**[11]** Franco Milicchio, Antonio DiCarlo, Alberto Paoluzzi, Vadim Shapiro. *A codimension-zero approach to discretizing and solving field problems*. Advanced Engineering Informatics, 22, 172–185, 2008.

(mohamed2016discrete)=
**[12]** M. S. Mohamed, A. N. Hirani, R. Samtaney. *Discrete exterior calculus discretization of incompressible Navier–Stokes equations over surface simplicial meshes*. Journal of Computational Physics, 312, 175–191, 2016.

(de2016subdivision)=
**[13]** Fernando de Goes, Mathieu Desbrun, Mark Meyer, Tony DeRose. *Subdivision Exterior Calculus for Geometry Processing*. ACM Transactions on Graphics 35(4), article 133, 2016. [Article](https://doi.org/10.1145/2897824.2925880)

(boom2022geometric)=
**[14]** Pieter D. Boom, Odysseas Kosmas, Lee Margetts, Andrey P. Jivkov. *A Geometric Formulation of Linear Elasticity Based on Discrete Exterior Calculus*. International Journal of Solids and Structures 236–237, article 111345, 2022. [Article](https://doi.org/10.1016/j.ijsolstr.2021.111345)

(berwick2021discrete)=
**[15]** Daniel Berwick-Evans, Anil N. Hirani, Mark D. Schubel. *Discrete Vector Bundles with Connection and the Bianchi Identity*. arXiv preprint arXiv:2104.10277, 2021.

(frankel2011geometry)=
**[16]** Theodore Frankel. *The geometry of physics: An introduction*. Cambridge University Press, 2011.

(evans2010partial)=
**[17]** L. C. Evans. *Partial differential equations*. American Mathematical Society, 19, 2010.

(audoly2010elasticity)=
**[18]** Basile Audoly, Yves Pomeau. *Elasticity and Geometry: From Hair Curls to the Non-linear Response of Shells*. Oxford University Press, 2010. [Authors’ table of contents](https://www.lmm.jussieu.fr/~audoly/research/AudolyPomeau_TOC.html)

(engquist1981one)=
**[19]** Björn Engquist, Stanley Osher. *One-sided difference approximations for nonlinear conservation laws*. Mathematics of Computation 36, 321–351, 1981. [Article](https://doi.org/10.1090/S0025-5718-1981-0606500-X)
