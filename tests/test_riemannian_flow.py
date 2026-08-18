r"""
Unit and Integration Tests for RiemannianTopologicalFlow.
"""

import numpy as np
import pytest

from riemannian_topo.manifolds import PoincareBall, Hypersphere
from riemannian_topo.adjoint_ode import AdjointODESolver, NeuralVectorField
from riemannian_topo.persistence import VietorisRipsEngine
from riemannian_topo.landscapes import TopologicalVectorizationEngine
from riemannian_topo.tda_datasets import generate_clifford_torus, generate_trefoil_knot, generate_poincare_clusters
from riemannian_topo.topological_flow import RiemannianTopologicalFlow


def test_poincare_ball_metric_and_geodesics():
    manifold = PoincareBall(curvature=1.0)
    x = np.array([0.2, -0.3])
    y = np.array([0.4, 0.1])

    # Metric tensor positive definiteness
    u = np.array([1.0, 0.5])
    inner = manifold.inner_product(x, u, u)
    assert inner > 0.0

    # Distance symmetry & positive definiteness
    d_xy = manifold.distance(x, y)
    d_yx = manifold.distance(y, x)
    assert np.isclose(d_xy, d_yx)
    assert d_xy > 0.0
    assert np.isclose(manifold.distance(x, x), 0.0, atol=1e-6)

    # Exponential and Logarithmic map inverse property: Log_x(Exp_x(v)) == v
    v = np.array([0.05, -0.05])
    exp_v = manifold.exp_map(x, v)
    v_rec = manifold.log_map(x, exp_v)
    assert np.allclose(v, v_rec, atol=1e-4)


def test_hypersphere_geometry():
    sphere = Hypersphere()
    x = sphere.project_manifold(np.array([1.0, 0.0, 0.0]))
    y = sphere.project_manifold(np.array([0.0, 1.0, 0.0]))

    # Great-circle distance between orthogonal unit vectors is pi/2
    d = sphere.distance(x, y)
    assert np.isclose(d, np.pi / 2.0, atol=1e-5)


def test_adjoint_ode_sensitivities():
    system = NeuralVectorField(state_dim=2, hidden_dim=8, seed=42)
    solver = AdjointODESolver(rk4_steps=20)
    z0 = np.array([0.1, 0.2])
    t_span = (0.0, 0.5)

    _, traj = solver.forward_solve(system, z0, t_span, system.params)
    z1 = traj[-1]
    assert z1.shape == (2,)

    grad_output = np.array([1.0, 0.5])
    grad_z0, grad_params = solver.adjoint_backward(system, z1, grad_output, t_span, system.params)

    assert grad_z0.shape == (2,)
    assert grad_params.shape == system.params.shape
    assert not np.isnan(grad_params).any()


def test_vietoris_rips_persistence():
    # Simple triangle metric space with 3 points
    dist_mat = np.array([
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
    ])
    rips = VietorisRipsEngine(max_dimension=1)
    diagram = rips.fit_transform(dist_mat)

    h0_pairs = diagram.get_dim(0)
    assert len(h0_pairs) >= 3


def test_topological_flow_evolution():
    manifold = PoincareBall(curvature=1.0)
    flow = RiemannianTopologicalFlow(manifold, state_dim=2, hidden_dim=8, rk4_steps=10)
    pts, _ = generate_poincare_clusters(n_per_cluster=5, n_clusters=2, seed=42)

    res = flow.evolve(pts)
    assert res.final_states.shape == pts.shape
    assert res.energy_loss >= 0.0

    loss = flow.fit_step(pts, learning_rate=0.01)
    assert isinstance(loss, float)
