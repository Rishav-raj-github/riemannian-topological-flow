r"""
Persistence Landscapes, Betti Curves, and Topological Metric Spaces.

Implements Bubenik's functional representation of persistence diagrams:
    λ_k(t) = k-th largest value of { Λ_{(b,d)}(t) }
where:
    Λ_{(b,d)}(t) = max(0, min(t - b, d - t))
"""

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
from .persistence import PersistenceDiagram, PersistencePair


@dataclass(frozen=True)
class BettiCurve:
    """Homological Betti number curve β_k(t) as a function of filtration parameter t."""
    dimension: int
    t_grid: np.ndarray
    betti_numbers: np.ndarray


@dataclass(frozen=True)
class PersistenceLandscape:
    """Multi-layer persistence landscape functions λ_1(t), ..., λ_k(t)."""
    dimension: int
    t_grid: np.ndarray
    layers: np.ndarray # (k_max x num_points)

    def l2_norm(self) -> float:
        """Computes exact L2 Hilbert space norm of landscape functions."""
        dt = float(self.t_grid[1] - self.t_grid[0]) if len(self.t_grid) > 1 else 1.0
        return float(np.sqrt(np.sum(self.layers ** 2) * dt))


class TopologicalVectorizationEngine:
    """
    Computes functional embeddings (Persistence Landscapes & Betti Curves)
    from discrete Persistence Diagrams.
    """

    def __init__(
        self,
        num_grid_points: int = 100,
        t_range: Optional[Tuple[float, float]] = None,
        max_landscape_layers: int = 5,
    ) -> None:
        self.num_grid_points = int(num_grid_points)
        self.t_range = t_range
        self.max_landscape_layers = int(max_landscape_layers)

    def compute_betti_curve(self, diagram: PersistenceDiagram, dimension: int = 1) -> BettiCurve:
        """Computes β_dim(t) = count({(b, d) : b <= t < d})."""
        pairs = [p for p in diagram.get_dim(dimension) if p.death > p.birth]
        if not pairs:
            t_grid = np.linspace(0.0, 1.0, self.num_grid_points)
            return BettiCurve(dimension=dimension, t_grid=t_grid, betti_numbers=np.zeros_like(t_grid))

        finite_deaths = [p.death for p in pairs if np.isfinite(p.death)]
        max_d = max(finite_deaths) if finite_deaths else max(p.birth for p in pairs) + 1.0
        min_b = min(p.birth for p in pairs)

        t_min = self.t_range[0] if self.t_range else min_b
        t_max = self.t_range[1] if self.t_range else max_d
        t_grid = np.linspace(t_min, t_max, self.num_grid_points)

        betti = np.zeros(self.num_grid_points, dtype=int)
        for idx, t in enumerate(t_grid):
            count = sum(1 for p in pairs if p.birth <= t < p.death)
            betti[idx] = count

        return BettiCurve(dimension=dimension, t_grid=t_grid, betti_numbers=betti)

    def compute_persistence_landscape(
        self,
        diagram: PersistenceDiagram,
        dimension: int = 1,
    ) -> PersistenceLandscape:
        """
        Computes the first K persistence landscape layers λ_1(t), ..., λ_K(t).
        """
        pairs = [p for p in diagram.get_dim(dimension) if np.isfinite(p.death) and p.death > p.birth]
        if not pairs:
            t_grid = np.linspace(0.0, 1.0, self.num_grid_points)
            return PersistenceLandscape(
                dimension=dimension,
                t_grid=t_grid,
                layers=np.zeros((self.max_landscape_layers, self.num_grid_points)),
            )

        t_min = self.t_range[0] if self.t_range else min(p.birth for p in pairs)
        t_max = self.t_range[1] if self.t_range else max(p.death for p in pairs)
        t_grid = np.linspace(t_min, t_max, self.num_grid_points)

        k_max = self.max_landscape_layers
        landscape_mat = np.zeros((k_max, self.num_grid_points), dtype=np.float64)

        for j, t in enumerate(t_grid):
            # Calculate tent function values for all persistence pairs at t
            tent_vals = []
            for p in pairs:
                b, d = p.birth, p.death
                if b <= t <= d:
                    val = min(t - b, d - t)
                    tent_vals.append(val)
                else:
                    tent_vals.append(0.0)

            # Sort in descending order to obtain k-th largest functions
            tent_vals.sort(reverse=True)
            for k in range(min(k_max, len(tent_vals))):
                landscape_mat[k, j] = tent_vals[k]

        return PersistenceLandscape(dimension=dimension, t_grid=t_grid, layers=landscape_mat)
