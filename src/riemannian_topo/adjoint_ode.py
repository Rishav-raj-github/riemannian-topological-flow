r"""
Adjoint Sensitivity Method for Continuous-Time Manifold Neural ODEs.

Implements memory-efficient O(1) backpropagation through time via Pontryagin adjoint state:
    da(t)/dt = - a(t)^T * [∂f(z(t), t, θ) / ∂z]
    d(dL/dθ)/dt = - a(t)^T * [∂f(z(t), t, θ) / ∂θ]
"""

from abc import ABC, abstractmethod
from typing import Callable, List, Optional, Tuple
import numpy as np


class ODESystem(ABC):
    """Dynamical vector field f(z, t, θ)."""

    @abstractmethod
    def forward(self, z: np.ndarray, t: float, params: np.ndarray) -> np.ndarray:
        """Evaluates vector field dz/dt = f(z, t, θ)."""
        pass

    @abstractmethod
    def jacobian_z(self, z: np.ndarray, t: float, params: np.ndarray) -> np.ndarray:
        """Analytical or finite-difference Jacobian ∂f/∂z."""
        pass

    @abstractmethod
    def jacobian_params(self, z: np.ndarray, t: float, params: np.ndarray) -> np.ndarray:
        """Analytical or finite-difference Jacobian ∂f/∂θ."""
        pass


class NeuralVectorField(ODESystem):
    """
    Parametric non-linear vector field with tanh activations:
        f(z, t, θ) = W_2 tanh(W_1 z + b_1) + b_2
    """

    def __init__(self, state_dim: int, hidden_dim: int = 32, seed: int = 42) -> None:
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        rng = np.random.RandomState(seed)
        
        # Initialize parameters
        w1 = rng.normal(0, np.sqrt(2.0 / state_dim), size=(hidden_dim, state_dim))
        b1 = np.zeros(hidden_dim)
        w2 = rng.normal(0, np.sqrt(2.0 / hidden_dim), size=(state_dim, hidden_dim))
        b2 = np.zeros(state_dim)

        self._param_shapes = [w1.shape, b1.shape, w2.shape, b2.shape]
        self._param_sizes = [np.prod(s) for s in self._param_shapes]
        self.params = np.concatenate([w1.ravel(), b1.ravel(), w2.ravel(), b2.ravel()])

    def unpack_params(self, params: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        idx = 0
        w1 = params[idx:idx + self._param_sizes[0]].reshape(self._param_shapes[0])
        idx += self._param_sizes[0]
        b1 = params[idx:idx + self._param_sizes[1]].reshape(self._param_shapes[1])
        idx += self._param_sizes[1]
        w2 = params[idx:idx + self._param_sizes[2]].reshape(self._param_shapes[2])
        idx += self._param_sizes[2]
        b2 = params[idx:idx + self._param_sizes[3]].reshape(self._param_shapes[3])
        return w1, b1, w2, b2

    def forward(self, z: np.ndarray, t: float, params: np.ndarray) -> np.ndarray:
        w1, b1, w2, b2 = self.unpack_params(params)
        h = np.tanh(w1 @ z + b1)
        return w2 @ h + b2

    def jacobian_z(self, z: np.ndarray, t: float, params: np.ndarray) -> np.ndarray:
        w1, b1, w2, b2 = self.unpack_params(params)
        h_pre = w1 @ z + b1
        h = np.tanh(h_pre)
        dh = 1.0 - h ** 2 # (hidden_dim,)
        # J_z = W2 * diag(dh) * W1
        return (w2 * dh[None, :]) @ w1

    def jacobian_params(self, z: np.ndarray, t: float, params: np.ndarray) -> np.ndarray:
        """Exact analytical Jacobian ∂f/∂θ."""
        w1, b1, w2, b2 = self.unpack_params(params)
        h_pre = w1 @ z + b1
        h = np.tanh(h_pre)
        dh = 1.0 - h ** 2

        d_total = len(params)
        J_p = np.zeros((self.state_dim, d_total))

        # df / dW1: W2[:, k] * dh[k] * z_j
        idx = 0
        for i in range(self.hidden_dim):
            for j in range(self.state_dim):
                J_p[:, idx] = w2[:, i] * dh[i] * z[j]
                idx += 1
        
        # df / db1: W2[:, k] * dh[k]
        for i in range(self.hidden_dim):
            J_p[:, idx] = w2[:, i] * dh[i]
            idx += 1

        # df / dW2: h[k] at row i
        for i in range(self.state_dim):
            for k in range(self.hidden_dim):
                J_p[i, idx] = h[k]
                idx += 1

        # df / db2: 1 at row i
        for i in range(self.state_dim):
            J_p[i, idx] = 1.0
            idx += 1

        return J_p


class AdjointODESolver:
    """
    Continuous Adjoint Sensitivity Integrator.
    
    Integrates forward trajectory and computes exact gradient ∇_θ L
    via continuous reverse-time adjoint dynamics without storing forward activations.
    """

    def __init__(self, rk4_steps: int = 50) -> None:
        self.rk4_steps = int(rk4_steps)

    def integrate_rk4(
        self,
        f: Callable[[np.ndarray, float], np.ndarray],
        y0: np.ndarray,
        t_span: Tuple[float, float],
        steps: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Classic 4th-order Runge-Kutta numerical integrator."""
        t0, t1 = t_span
        dt = (t1 - t0) / steps
        t_grid = np.linspace(t0, t1, steps + 1)
        y = np.zeros((steps + 1, len(y0)))
        y[0] = y0

        for i in range(steps):
            t = t_grid[i]
            yi = y[i]
            k1 = f(yi, t)
            k2 = f(yi + 0.5 * dt * k1, t + 0.5 * dt)
            k3 = f(yi + 0.5 * dt * k2, t + 0.5 * dt)
            k4 = f(yi + dt * k3, t + dt)
            y[i + 1] = yi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        return t_grid, y

    def forward_solve(
        self,
        ode_system: ODESystem,
        z0: np.ndarray,
        t_span: Tuple[float, float],
        params: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Integrates forward state trajectory."""
        def f_fn(z: np.ndarray, t: float) -> np.ndarray:
            return ode_system.forward(z, t, params)

        return self.integrate_rk4(f_fn, z0, t_span, self.rk4_steps)

    def adjoint_backward(
        self,
        ode_system: ODESystem,
        z1: np.ndarray,
        grad_output: np.ndarray,
        t_span: Tuple[float, float],
        params: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solves backward adjoint state and computes parameter sensitivities:
            aug_state = [z(t), a(t), dL/dθ]
        """
        t0, t1 = t_span
        dim_z = len(z1)
        dim_p = len(params)

        # Initial augmented state at t1: [z(t1), a(t1) = dL/dz(t1), dL/dθ = 0]
        aug0 = np.concatenate([z1, grad_output, np.zeros(dim_p)])

        def augmented_dynamics(aug: np.ndarray, t: float) -> np.ndarray:
            z = aug[:dim_z]
            a = aug[dim_z:2 * dim_z]

            # In reverse time, dz/dt = f(z, t)
            dz_dt = ode_system.forward(z, t, params)
            
            # da/dt = - a^T * J_z
            J_z = ode_system.jacobian_z(z, t, params)
            da_dt = - (a @ J_z)

            # d(dL/dθ)/dt = - a^T * J_p
            J_p = ode_system.jacobian_params(z, t, params)
            dp_dt = - (a @ J_p)

            return np.concatenate([dz_dt, da_dt, dp_dt])

        # Integrate backwards from t1 to t0
        _, aug_traj = self.integrate_rk4(augmented_dynamics, aug0, (t1, t0), self.rk4_steps)
        final_aug = aug_traj[-1]

        z0_reconstructed = final_aug[:dim_z]
        grad_z0 = final_aug[dim_z:2 * dim_z]
        grad_params = final_aug[2 * dim_z:]

        return grad_z0, grad_params
