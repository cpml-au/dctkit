import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dctkit.dec import cochain as C
from dctkit.mesh.complex import Complex


def test_from_edges_incidence_and_stars(setup_test):
    # Vertex 1 is isolated. The final edge joins the padding vertex to itself.
    edges = np.array([[2, 0], [3, 2], [0, 3], [4, 4]])
    weights = np.array([-0.5, 2., 3., 0.])
    areas = np.array([4., 1., 2., 3., 0.])
    mesh = Complex.from_edges(edges, 5, 3, star1=weights, star0=areas)
    np.testing.assert_array_equal(mesh.S[1], edges)
    u = C.CochainP0(mesh, np.array([1., 7., 4., 6., 0.]))
    du = C.coboundary(u)
    np.testing.assert_array_equal(du.coeffs[:, 0], [-3., -2., 5., 0.])
    np.testing.assert_array_equal(C.star(u).coeffs[:, 0], [4., 7., 8., 18., 0.])
    flux = C.star(du)
    assert (flux.dim, flux.is_primal) == (2, False)
    balance = C.coboundary(flux)
    assert (balance.dim, balance.is_primal) == (3, False)
    np.testing.assert_array_equal(balance.coeffs[:, 0], [13.5, 0., 5.5, -19., 0.])


def test_from_edges_batched_learned_star(setup_test):
    edges = jnp.array([[[1, 0], [1, 2], [3, 3]], [[0, 2], [2, 1], [3, 3]]])
    weights = jnp.array([[-0.5, 1.5, 0.], [1.25, 2., 0.]])
    u = np.array([2., 1., 4., 0.])
    log_scale = jnp.array([[0.1, 0.3, -0.2], [-0.4, 0.25, 0.5]])

    def energy(edges, weights, log_scale):
        mesh = Complex.from_edges(edges, len(u), 2, star1=weights * jnp.exp(log_scale))
        du = C.coboundary(C.CochainP0(mesh, u))
        residual = -C.coboundary(C.star(du)).coeffs[:, 0]
        return 0.5 * jnp.dot(u, residual)

    energies, gradients = jax.jit(jax.vmap(jax.value_and_grad(energy, argnums=2)))(
        edges, weights, log_scale)
    differences = u[edges[:, :, 1]] - u[edges[:, :, 0]]
    expected = 0.5 * weights * jnp.exp(log_scale) * differences**2
    np.testing.assert_allclose(energies, expected.sum(axis=1))
    np.testing.assert_allclose(gradients, expected)


def test_from_edges_without_metric(setup_test):
    mesh = Complex.from_edges(np.empty((0, 2), dtype=int), 3, 2)
    assert mesh.hodge_star == {}
    dc = C.coboundary(C.CochainD1(mesh, jnp.empty((0, 1))))
    np.testing.assert_array_equal(dc.coeffs, np.zeros((3, 1)))
    with pytest.raises(ValueError, match="star1"):
        Complex.from_edges([[0, 1]], 2, 2, star1=[1., 2.])
