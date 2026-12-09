"""Time one JIT-compiled Poisson residual on a reproducible irregular 2D mesh."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import jax
import numpy as np
from scipy.spatial import Delaunay

import dctkit as dt
from dctkit.dec import cochain as C
from dctkit.mesh.simplex import SimplicialComplex
from dctkit.physics.poisson import poisson_residual


def irregular_mesh(rng):
    side = 192
    axis = np.arange(side, dtype=np.float64)
    points = np.stack(np.meshgrid(axis, axis), axis=-1)
    interior = points[1:-1, 1:-1]
    interior += rng.uniform(-0.4, 0.4, interior.shape)
    points = rng.permutation(points.reshape(-1, 2)) / (side - 1)
    triangles = Delaunay(points).simplices  # Counterclockwise in 2D.
    mesh = SimplicialComplex(triangles, points, space_dim=2)
    mesh.get_hodge_star()
    return mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("platform", choices=["cpu", "gpu"])
    reference = parser.add_mutually_exclusive_group(required=True)
    reference.add_argument("--save-reference", type=Path)
    reference.add_argument("--compare", type=Path)
    args = parser.parse_args()

    dt.config(dt.FloatDtype.float64, dt.Platform[args.platform])
    rng = np.random.default_rng(42)
    mesh = irregular_mesh(rng)
    u, f = jax.device_put(rng.normal(size=(2, mesh.num_nodes)))

    @jax.jit
    def residual(u, f):
        return poisson_residual(C.CochainP0(mesh, u), C.CochainD2(mesh, f), 1.7).coeffs

    for _ in range(10):
        result = residual(u, f).block_until_ready()
    times = []
    for _ in range(100):
        start = perf_counter_ns()
        residual(u, f).block_until_ready()
        times.append((perf_counter_ns() - start) / 1e6)

    q25, median, q75 = np.percentile(times, [25, 50, 75])
    print(f"{jax.devices()[0]} | JAX {jax.__version__} | "
          f"{mesh.num_nodes} vertices, {len(mesh.S[1])} edges, {len(mesh.S[2])} triangles")
    print(f"Median {median:.4f} ms, IQR [{q25:.4f}, {q75:.4f}] ms")
    result = np.asarray(result)
    if args.save_reference:
        np.savez(args.save_reference, result=result, median_ms=median)
    else:
        with np.load(args.compare) as baseline:
            np.testing.assert_allclose(result, baseline["result"], rtol=1e-12, atol=1e-12)
            error = np.max(np.abs(result - baseline["result"]))
            print(f"Speedup {baseline['median_ms'] / median:.3f}x, max abs error {error:.3g}")


if __name__ == "__main__":
    main()
