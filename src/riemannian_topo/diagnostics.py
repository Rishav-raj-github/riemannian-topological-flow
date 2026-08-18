r"""
Riemannian Geometry and Topological Invariant Diagnostics.
"""

from typing import Dict
import numpy as np
from .manifolds import RiemannianManifold, PoincareBall, Hypersphere
from .persistence import PersistenceDiagram


def compute_pairwise_geodesic_matrix(manifold: RiemannianManifold, points: np.ndarray) -> np.ndarray:
    """Computes full (N x N) Riemannian geodesic distance matrix."""
    n = points.shape[0]
    dist_mat = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            d = manifold.distance(points[i], points[j])
            dist_mat[i, j] = d
            dist_mat[j, i] = d
    return dist_mat


def compute_topological_summary(diagram: PersistenceDiagram) -> Dict[str, float]:
    """Extracts summary statistics from persistence diagram."""
    p0 = diagram.get_dim(0)
    p1 = diagram.get_dim(1)

    p0_lifetimes = [p.lifetime for p in p0 if np.isfinite(p.death)]
    p1_lifetimes = [p.lifetime for p in p1 if np.isfinite(p.death)]

    return {
        "num_h0_features": len(p0),
        "num_h1_features": len(p1),
        "max_h1_lifetime": max(p1_lifetimes) if p1_lifetimes else 0.0,
        "total_persistence_h1": float(sum(p1_lifetimes)),
    }
