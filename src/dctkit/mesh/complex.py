"""Discrete complexes constructed from externally supplied incidence and metric data."""

from dataclasses import dataclass, field

import jax.numpy as jnp
from jax import Array


@dataclass(frozen=True)
class Complex:
    """Simplex counts, connectivity, and Hodge diagonals for DEC operators."""

    dim: int
    counts: tuple[int, ...]
    S: dict[int, Array]
    boundary: dict[int, tuple[Array, Array, Array]]
    hodge_star: dict[int, Array]
    hodge_star_inverse: dict[int, Array] = field(default_factory=dict)

    @classmethod
    def from_edges(cls, edges, num_nodes: int, dim: int, *, star1=None, star0=None):
        """Construct the vertex–edge part of a complex of topological dimension `dim`.

        Each row of `edges` gives the tail and head in the caller's vertex numbering
        (0 through `num_nodes - 1`). Edge order, orientation and isolated vertices
        are preserved. A self-edge has zero boundary. The optional primal Hodge
        diagonals contain one entry per edge (`star1`) or vertex (`star0`).
        Signed and zero entries are used directly.

        Inside a JAX transformation, supply static `num_nodes` and `dim`. The edge
        indices and Hodge diagonals may be traced arrays.
        """
        edges = jnp.asarray(edges)
        if (edges.ndim != 2 or edges.shape[1] != 2
                or not jnp.issubdtype(edges.dtype, jnp.integer)):
            raise ValueError("edges must be an integer array of shape (num_edges, 2)")
        if dim < 1 or num_nodes < 0:
            raise ValueError("dim must be positive and num_nodes must be nonnegative")

        num_edges = edges.shape[0]
        counts = (num_nodes, num_edges)
        stars = {}
        for degree, values in enumerate((star0, star1)):
            if values is not None:
                diagonal = jnp.asarray(values)
                if diagonal.shape != (counts[degree],):
                    raise ValueError(
                        f"star{degree} must have shape ({counts[degree]},)")
                stars[degree] = diagonal

        edge_ids = jnp.arange(num_edges)
        ones = jnp.ones(num_edges, dtype=edge_ids.dtype)
        boundary = (jnp.concatenate((edges[:, 1], edges[:, 0])),
                    jnp.concatenate((edge_ids, edge_ids)),
                    jnp.concatenate((ones, -ones)))
        return cls(dim, counts, {1: edges}, {1: boundary}, stars)
