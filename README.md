# RiemannianTopologicalFlow: Geometric Deep Learning, Manifold ODEs & Algebraic Topology

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Topology: Homology Z2](https://img.shields.io/badge/Topology-Vietoris--Rips%20%7C%20GF(2)-magenta.svg)](#)

A high-performance research framework combining continuous-time Riemannian Manifold Ordinary Differential Equations (ODEs), $O(1)$-memory Adjoint Sensitivity optimization, and Differentiable Topological Data Analysis (TDA).

---

## Architecture & Mathematical Foundations

```mermaid
graph LR
    A[Initial Manifold Points z_0 in M] --> B[Riemannian Neural Vector Field dz/dt = f_theta]
    B --> C[Adjoint ODE Solver RK4]
    C --> D[Evolved State Trajectory z_1]
    D --> E[Pairwise Geodesic Distance Tensor d_M]
    E --> F[Vietoris-Rips Simplicial Filtration]
    F --> G[GF 2 Persistence Diagrams]
    G --> H[Persistence Landscapes & Betti Curves]
    H --> I[Adjoint Backprop O 1 Memory Gradient]
```

### 1. Poincaré Hyperbolic Geometry
For points in the Poincaré ball $\mathbb{B}_c^n = \{x \in \mathbb{R}^n : c\|x\|^2 < 1\}$, the Riemannian metric tensor is:
$$g_x = \left(\frac{2}{1 - c\|x\|^2}\right)^2 I_n$$
with hyperbolic geodesic distance:
$$d_{\mathbb{B}}(x, y) = \frac{1}{\sqrt{c}}\operatorname{arcosh}\left(1 + \frac{2c\|x - y\|^2}{(1 - c\|x\|^2)(1 - c\|y\|^2)}\right)$$

### 2. Continuous Adjoint Sensitivity Method
Sensitivities $\frac{\partial \mathcal{L}}{\partial \theta}$ are computed in reverse time via Pontryagin's maximum principle without caching forward intermediate activations:
$$\frac{da(t)}{dt} = - a(t)^T \frac{\partial f_\theta(z(t), t)}{\partial z}, \quad \frac{d}{dt}\left(\frac{\partial \mathcal{L}}{\partial \theta}\right) = - a(t)^T \frac{\partial f_\theta(z(t), t)}{\partial \theta}$$

### 3. Persistent Homology & Persistence Landscapes
Calculates exact boundary matrix reduction over $\mathbb{Z}_2$, yielding persistence diagrams $\{(b_i, d_i)\}$ vectorized via Bubenik's persistence landscapes:
$$\lambda_k(t) = \operatorname{k-max}_{i} \max\left(0, \min(t - b_i, d_i - t)\right)$$

---

## Installation & Testing

```bash
pip install -e .
pytest tests/
```
