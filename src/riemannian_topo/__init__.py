"""
RiemannianTopologicalFlow: Geometric Deep Learning, Manifold ODEs, and Algebraic Topology.
"""

from .manifolds import PoincareBall, Hypersphere, RiemannianManifold
from .adjoint_ode import AdjointODESolver, ODESystem
from .persistence import VietorisRipsEngine, PersistenceDiagram
from .landscapes import PersistenceLandscape, BettiCurve
from .topological_flow import RiemannianTopologicalFlow
from .tda_datasets import generate_clifford_torus, generate_trefoil_knot, generate_poincare_clusters

__version__ = "0.1.0"
__all__ = [
    "PoincareBall",
    "Hypersphere",
    "RiemannianManifold",
    "AdjointODESolver",
    "ODESystem",
    "VietorisRipsEngine",
    "PersistenceDiagram",
    "PersistenceLandscape",
    "BettiCurve",
    "RiemannianTopologicalFlow",
    "generate_clifford_torus",
    "generate_trefoil_knot",
    "generate_poincare_clusters",
]
