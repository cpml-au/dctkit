# dctkit - Discrete Calculus Toolkit

[![Linting and testing](https://github.com/cpml-au/dctkit/actions/workflows/tests.yml/badge.svg)](https://github.com/cpml-au/dctkit/actions/workflows/tests.yml)
[![Docs](https://readthedocs.org/projects/dctkit/badge/?version=latest)](https://dctkit.readthedocs.io/en/latest/?badge=latest)

<img src="figures/stanford_bunny.png" alt="Stanford bunny mesh" width="220" />
<img src="figures/cow.png" alt="Cow mesh" width="260" />

`dctkit` implements operators from Algebraic Topology, Discrete Exterior Calculus and
Discrete Differential Geometry to provide a _mathematical language for building discrete physical models_.

Features:

- uses [JAX](https://github.com/jax-ml/jax) as a backend for numerical computations
- imports line, triangle, and tetrahedral meshes and computes boundary and coboundary
  operators, circumcenters, and primal and dual volumes
- manipulation of (primal/dual) cochains: addition, multiplication by scalar, inner
  product, wedge product, coboundary, Hodge star, codifferential, Laplace-de Rham
- manipulation of vector-valued and tensor-valued cochains: discrete vector and tensor
  fields and discrete flat operators
- interface to the [`pygmo`](https://github.com/esa/pygmo2) optimization library
- optimization with [PETSc TAO](https://petsc.org), plus an experimental SNES
  nonlinear-solver example
- routines for solving optimal control problems
- implementation of discrete physical models: Dirichlet energy, Poisson, Euler's
  Elastica, isotropic linear elasticity

## Installation

Clone the repository, create the environment with [Mamba](https://github.com/mamba-org/mamba),
and install dctkit in editable mode.

```bash
git clone https://github.com/cpml-au/dctkit.git
cd dctkit
mamba env create -f environment.yaml
mamba activate dctkit
python -m pip install -e .
```

Run the tests from the repository root.

```bash
tox
```

Build the documentation.

```bash
tox -e docs
```

Run the Poisson benchmarks.

```bash
sh ./bench/run_bench
```

The launcher times SciPy, pygmo, and JAXopt on CPU and also times JAXopt on GPU
when JAX selects a GPU backend. It writes `bench_results.md` in the current directory.

## Usage

Read the full [documentation](https://dctkit.readthedocs.io/en/latest/) (including API
docs).

The following example solves the unit-diffusivity Poisson equation
$-u''=1$ on $[0,1]$ with $u(0)=0$ and the natural boundary condition $u'(1)=0$.

```python
import dctkit as dt
from dctkit import config
from dctkit.mesh import util
from dctkit.dec import cochain as C
from dctkit.math.opt import optctrl as oc
import jax.numpy as jnp
from matplotlib.pyplot import plot

# configure the JAX backend: sets precision and platform (CPU/GPU)
# defaults: float64 precision and CPU platform
# MUST be called before using any function of dctkit
config()

# generate mesh and create SimplicialComplex object
num_nodes = 10
L = 1.
mesh, _ = util.generate_line_mesh(num_nodes, L)
S = util.build_complex_from_mesh(mesh)

# compute Hodge star operator for later use
S.get_hodge_star()

# initial guess for the solution vector (coefficients of a primal 0-cochain)
# except for the node 0, where the boundary condition is prescribed
u = jnp.ones(num_nodes-1, dtype=dt.float_dtype)

# source term (primal 0-cochain)
f = C.CochainP0(complex=S, coeffs=jnp.ones(num_nodes))

# discrete Dirichlet energy with source term
def energy(u):
    # impose the Dirichlet condition at x=0
    u = jnp.insert(u, 0, 0.)
    uc = C.CochainP0(complex=S, coeffs=u)
    du = C.coboundary(uc)
    return 0.5 * C.inner(du, du) - C.inner(uc, f)

# set optimization problem
prb = oc.OptimizationProblem(dim=num_nodes-1, state_dim=num_nodes-1, objfun=energy)
# set additional arguments (empty dictionary) of the objective function,
# other than the state array
prb.set_obj_args({})

x = prb.solve(x0=u)

# add boundary condition
x = jnp.insert(x, 0, 0.)

plot(S.node_coords[:, 0], x)
```

## Repositories using dctkit

The following projects leverage dctkit as their discrete calculus toolkit. If you have a project you would like to showcase, please submit a pull request with your repository details to be included in this list.

- [SR-DEC_Examples](https://github.com/cpml-au/SR-DEC_Examples): benchmarks for symbolic regression paired with discrete exterior calculus.
- [SR-Traffic](https://github.com/cpml-au/SR-Traffic): symbolic regression of fundamental diagrams of first-order traffic flow models.

## Acknowledgements

This work is supported by the European Union (European Research Council (ERC), ALPS, 101039481). Views and opinions expressed are however those of the author(s) only and do not necessarily reflect those of the European Union or the ERC Executive Agency. Neither the European Union nor the granting authority can be held responsible for them.

## License

Copyright © 2022 Computational Physics and Machine Learning Lab. Distributed under the [MIT License](https://github.com/cpml-au/dctkit/blob/master/LICENSE.txt).
