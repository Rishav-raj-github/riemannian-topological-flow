r"""
Topological Datasets: Clifford Torus, Trefoil Knot, and Poincaré Hyperbolic Clusters.
"""

from typing import Tuple
import numpy as np


def generate_clifford_torus(n_samples: int = 400, noise: float = 0.05, seed: int = 42) -> np.ndarray:
    """
    Generates point cloud on the Clifford Torus embedded in S^3 ⊂ R^4:
        T^2 = { (cos(u), sin(u), cos(v), sin(v)) / sqrt(2) : u, v in [0, 2π) }
    Theoretical Betti numbers: β_0 = 1, β_1 = 2, β_2 = 1.
    """
    rng = np.random.RandomState(seed)
    u = rng.uniform(0, 2 * np.pi, size=n_samples)
    v = rng.uniform(0, 2 * np.pi, size=n_samples)

    x1 = np.cos(u) / np.sqrt(2.0)
    x2 = np.sin(u) / np.sqrt(2.0)
    x3 = np.cos(v) / np.sqrt(2.0)
    x4 = np.sin(v) / np.sqrt(2.0)

    X = np.stack([x1, x2, x3, x4], axis=1)
    if noise > 0:
        X += rng.normal(0, noise, size=X.shape)
        # Re-project to S^3
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / norms

    return X


def generate_trefoil_knot(n_samples: int = 300, noise: float = 0.02, seed: int = 42) -> np.ndarray:
    """
    Generates parametric trefoil knot (2, 3)-torus knot in R^3:
        x = sin(t) + 2 sin(2t)
        y = cos(t) - 2 cos(2t)
        z = -sin(3t)
    """
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 2 * np.pi, n_samples, endpoint=False)
    x = np.sin(t) + 2.0 * np.sin(2.0 * t)
    y = np.cos(t) - 2.0 * np.cos(2.0 * t)
    z = -np.sin(3.0 * t)

    X = np.stack([x, y, z], axis=1)
    if noise > 0:
        X += rng.normal(0, noise, size=X.shape)
    return X


def generate_poincare_clusters(
    n_per_cluster: int = 50,
    n_clusters: int = 4,
    curvature: float = 1.0,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates hierarchically branched clusters inside Poincaré Disk D^2.
    """
    rng = np.random.RandomState(seed)
    points = []
    labels = []

    radii = [0.4, 0.7, 0.85]
    for k in range(n_clusters):
        angle = 2.0 * np.pi * k / n_clusters
        r = radii[k % len(radii)]
        center = np.array([r * np.cos(angle), r * np.sin(angle)])

        # Sample Gaussian tangent displacements and map into disk via exponential map
        disp = rng.normal(0, 0.08, size=(n_per_cluster, 2))
        cluster_pts = center + disp
        
        # Clip inside Poincaré disk: ||x|| < 1 / sqrt(c)
        max_r = 0.95 / np.sqrt(curvature)
        norms = np.linalg.norm(cluster_pts, axis=1, keepdims=True)
        scale = np.where(norms > max_r, max_r / norms, 1.0)
        cluster_pts = cluster_pts * scale

        points.append(cluster_pts)
        labels.extend([k] * n_per_cluster)

    return np.vstack(points), np.array(labels)
