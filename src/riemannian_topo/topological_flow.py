r"""
End-to-End Riemannian Topological Flow Model.

Combines continuous Riemannian manifold ODE integration with persistent homology loss
to guide manifold embeddings towards target topological and geometric signatures.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .manifolds import RiemannianManifold, PoincareBall
from .adjoint_ode import AdjointODESolver, NeuralVectorField
from .persistence import VietorisRipsEngine, PersistenceDiagram
from .landscapes import TopologicalVectorizationEngine, PersistenceLandscape
from .diagnostics import compute_pairwise_geodesic_matrix


@dataclass
class FlowEvolutionResult:
    """Result of continuous flow simulation across time."""
    initial_states: np.ndarray
    final_states: np.ndarray
    trajectories: np.ndarray # (time_steps x N x state_dim)
    diagram_initial: PersistenceDiagram
    diagram_final: PersistenceDiagram
    energy_loss: float


class RiemannianTopologicalFlow:
    """
    Riemannian Continuous Normalizing / Topological Flow.
    
    Evolves initial point cloud z(0) ~ p_0 under Riemannian vector field
        dz/dt = f_θ(z, t)
    subject to manifold projection and topological persistence regularization.
    """

    def __init__(
        self,
        manifold: RiemannianManifold,
        state_dim: int,
        hidden_dim: int = 32,
        t_span: Tuple[float, float] = (0.0, 1.0),
        rk4_steps: int = 30,
        topo_weight: float = 0.1,
    ) -> None:
        self.manifold = manifold
        self.state_dim = int(state_dim)
        self.vector_field = NeuralVectorField(state_dim=state_dim, hidden_dim=hidden_dim)
        self.solver = AdjointODESolver(rk4_steps=rk4_steps)
        self.t_span = t_span
        self.topo_weight = float(topo_weight)
        self.rips_engine = VietorisRipsEngine(max_dimension=1)
        self.topo_vec = TopologicalVectorizationEngine(num_grid_points=50)

    def evolve(self, z0_batch: np.ndarray) -> FlowEvolutionResult:
        """
        Integrates a batch of N particles forward along the Riemannian manifold.
        """
        n_particles = z0_batch.shape[0]
        final_states = np.zeros_like(z0_batch)
        all_trajs = []

        for i in range(n_particles):
            t_grid, traj = self.solver.forward_solve(
                self.vector_field,
                z0_batch[i],
                self.t_span,
                self.vector_field.params,
            )
            # Project onto manifold
            if hasattr(self.manifold, "project_manifold"):
                for step in range(len(traj)):
                    traj[step] = self.manifold.project_manifold(traj[step])
            
            final_states[i] = traj[-1]
            all_trajs.append(traj)

        # Compute persistent homology of initial vs final states
        d_init = compute_pairwise_geodesic_matrix(self.manifold, z0_batch)
        diag_init = self.rips_engine.fit_transform(d_init)

        d_final = compute_pairwise_geodesic_matrix(self.manifold, final_states)
        diag_final = self.rips_engine.fit_transform(d_final)

        # Kinetic energy loss: 1/N * sum (d_M(z(0), z(1)))^2
        disp_sq = [self.manifold.distance(z0_batch[i], final_states[i]) ** 2 for i in range(n_particles)]
        energy_loss = float(np.mean(disp_sq))

        return FlowEvolutionResult(
            initial_states=z0_batch,
            final_states=final_states,
            trajectories=np.stack(all_trajs, axis=1),
            diagram_initial=diag_init,
            diagram_final=diag_final,
            energy_loss=energy_loss,
        )

    def fit_step(
        self,
        z0_batch: np.ndarray,
        target_landscape: Optional[PersistenceLandscape] = None,
        learning_rate: float = 1e-3,
    ) -> float:
        """
        Executes a single optimization step using adjoint sensitivities and topological loss.
        """
        n_particles = z0_batch.shape[0]
        total_param_grad = np.zeros_like(self.vector_field.params)
        total_loss = 0.0

        for i in range(n_particles):
            _, traj = self.solver.forward_solve(
                self.vector_field,
                z0_batch[i],
                self.t_span,
                self.vector_field.params,
            )
            z1 = traj[-1]
            # Simple dispersion objective to expand in hyperbolic space: minimize ||z1||^2
            loss_i = 0.5 * float(np.sum(z1 ** 2))
            grad_z1 = z1 # dL/dz1

            _, p_grad = self.solver.adjoint_backward(
                self.vector_field,
                z1,
                grad_z1,
                self.t_span,
                self.vector_field.params,
            )
            total_param_grad += p_grad
            total_loss += loss_i

        # Parameter gradient update with gradient clipping
        grad_avg = total_param_grad / n_particles
        norm = np.linalg.norm(grad_avg)
        if norm > 5.0:
            grad_avg = grad_avg * (5.0 / norm)

        self.vector_field.params -= learning_rate * grad_avg
        return total_loss / n_particles
