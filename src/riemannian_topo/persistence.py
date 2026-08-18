r"""
Differentiable Persistent Homology & Vietoris-Rips Filtration Engine.

Computes exact boundary matrix reduction over GF(2) / Z_2 field, persistence pairs,
birth-death intervals, and topological invariant summaries.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple
import numpy as np


@dataclass(frozen=True)
class PersistencePair:
    """Homological feature with dimension, birth radius, and death radius."""
    dimension: int
    birth: float
    death: float

    @property
    def lifetime(self) -> float:
        return self.death - self.birth


@dataclass
class PersistenceDiagram:
    """Collection of persistence pairs partitioned by homology dimension."""
    pairs_by_dim: Dict[int, List[PersistencePair]]

    def get_dim(self, dimension: int) -> List[PersistencePair]:
        return self.pairs_by_dim.get(dimension, [])

    def to_array(self, dimension: int) -> np.ndarray:
        """Returns (M x 2) array of [birth, death] coordinates."""
        pairs = self.get_dim(dimension)
        if not pairs:
            return np.zeros((0, 2), dtype=np.float64)
        return np.array([[p.birth, p.death] for p in pairs], dtype=np.float64)


class VietorisRipsEngine:
    """
    Vietoris-Rips Complex and Persistent Homology Solver.
    
    Given a finite metric space (X, d), constructs the filtered simplicial complex:
        VR(X, ε) = { σ ⊆ X : diam(σ) ≤ 2ε }
    and computes homology groups H_k(VR(X, ε); Z_2).
    """

    def __init__(self, max_dimension: int = 1, max_edge_length: Optional[float] = None) -> None:
        self.max_dim = int(max_dimension)
        self.max_edge_length = max_edge_length

    def fit_transform(self, distance_matrix: np.ndarray) -> PersistenceDiagram:
        """
        Computes persistent homology from an (N x N) pairwise metric distance matrix.
        """
        n = distance_matrix.shape[0]
        if distance_matrix.shape != (n, n):
            raise ValueError(f"Distance matrix must be square, got {distance_matrix.shape}")

        # 0-simplices (vertices)
        simplices: List[Tuple[float, Tuple[int, ...]]] = []
        for i in range(n):
            simplices.append((0.0, (i,)))

        # 1-simplices (edges)
        for i in range(n):
            for j in range(i + 1, n):
                dist = float(distance_matrix[i, j])
                if self.max_edge_length is None or dist <= self.max_edge_length:
                    simplices.append((dist, (i, j)))

        # 2-simplices (triangles) if max_dim >= 1
        if self.max_dim >= 1:
            for i in range(n):
                for j in range(i + 1, n):
                    d_ij = distance_matrix[i, j]
                    for k in range(j + 1, n):
                        d_ik = distance_matrix[i, k]
                        d_jk = distance_matrix[j, k]
                        max_d = max(d_ij, d_ik, d_jk)
                        if self.max_edge_length is None or max_d <= self.max_edge_length:
                            simplices.append((max_d, (i, j, k)))

        # Sort simplices by filtration value (diameter), then dimension
        simplices.sort(key=lambda s: (s[0], len(s[1])))

        # Index simplices
        simplex_to_idx = {s[1]: idx for idx, s in enumerate(simplices)}
        m = len(simplices)

        # Build boundary matrix in sparse column format
        # boundary[j] = set of boundary simplex indices for simplex j
        boundary: List[List[int]] = [[] for _ in range(m)]
        for j, (diam, sigma) in enumerate(simplices):
            dim = len(sigma) - 1
            if dim > 0:
                # Boundary is sum of faces with omitted vertices
                faces = []
                for remove_idx in range(len(sigma)):
                    face = sigma[:remove_idx] + sigma[remove_idx + 1:]
                    if face in simplex_to_idx:
                        faces.append(simplex_to_idx[face])
                faces.sort()
                boundary[j] = faces

        # Standard persistent homology reduction algorithm over Z_2
        # Pivot table: pivot[r] = column index j that has low(j) = r
        pivot_to_col: Dict[int, int] = {}
        pairs_by_dim: Dict[int, List[PersistencePair]] = {d: [] for d in range(self.max_dim + 1)}

        for j in range(m):
            col = boundary[j]
            while col:
                low = col[-1]
                if low in pivot_to_col:
                    other_col = boundary[pivot_to_col[low]]
                    # Symmetric difference in Z_2
                    col_set = set(col) ^ set(other_col)
                    col = sorted(list(col_set))
                    boundary[j] = col
                else:
                    pivot_to_col[low] = j
                    birth = simplices[low][0]
                    death = simplices[j][0]
                    dim = len(simplices[low][1]) - 1
                    if death > birth and dim <= self.max_dim:
                        pairs_by_dim[dim].append(PersistencePair(dimension=dim, birth=birth, death=death))
                    break

        # Unpaired simplices give infinite persistence (essential homology)
        for i, (diam, sigma) in enumerate(simplices):
            dim = len(sigma) - 1
            if dim <= self.max_dim and i not in pivot_to_col and not boundary[i]:
                # Infinite feature
                pairs_by_dim[dim].append(PersistencePair(dimension=dim, birth=diam, death=np.inf))

        return PersistenceDiagram(pairs_by_dim=pairs_by_dim)
