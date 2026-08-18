"""
Riemannian Manifold Geometry: Poincaré Ball (Hyperbolic) and Hypersphere (Spherical).

Implements exact metric tensors, geodesic distances, Exponential maps, Logarithmic maps,
and Parallel Transport operations.
"""

from abc import ABC, abstractmethod
from typing import Optional, Tuple
import numpy as np


class RiemannianManifold(ABC):
    """Abstract base class for Riemannian manifolds."""

    @abstractmethod
    def inner_product(self, x: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
        """Riemannian metric g_x(u, v)."""
        pass

    @abstractmethod
    def distance(self, x: np.ndarray, y: np.ndarray) -> float:
        """Geodesic distance d_M(x, y)."""
        pass

    @abstractmethod
    def exp_map(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Riemannian Exponential map Exp_x(v): T_x M -> M."""
        pass

    @abstractmethod
    def log_map(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Riemannian Logarithmic map Log_x(y): M -> T_x M."""
        pass

    @abstractmethod
    def project_tangent(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Projects ambient Euclidean vector v into tangent space T_x M."""
        pass


class PoincareBall(RiemannianManifold):
    """
    Poincaré Ball Model of Hyperbolic Space B_c^n with constant negative curvature -c (c > 0).
    
    Metric tensor:
        g_x = (lambda_c(x))^2 * I_n
        lambda_c(x) = 2 / (1 - c * ||x||^2)
    """

    def __init__(self, curvature: float = 1.0, eps: float = 1e-7) -> None:
        if curvature <= 0:
            raise ValueError(f"Curvature must be positive for Poincaré ball, got {curvature}")
        self.c = float(curvature)
        self.eps = float(eps)

    def conformal_factor(self, x: np.ndarray) -> float:
        """lambda_c(x) = 2 / (1 - c * ||x||^2)."""
        norm_sq = float(np.sum(x ** 2))
        val = 1.0 - self.c * norm_sq
        val = max(val, self.eps)
        return 2.0 / val

    def mobius_add(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Möbius addition in Poincaré ball:
            x ⊕_c y = [ (1 + 2c<x,y> + c||y||^2)x + (1 - c||x||^2)y ] / (1 + 2c<x,y> + c^2||x||^2||y||^2)
        """
        x2 = float(np.sum(x ** 2))
        y2 = float(np.sum(y ** 2))
        xy = float(np.dot(x, y))
        
        num = (1.0 + 2.0 * self.c * xy + self.c * y2) * x + (1.0 - self.c * x2) * y
        denom = 1.0 + 2.0 * self.c * xy + (self.c ** 2) * x2 * y2
        denom = max(denom, self.eps)
        res = num / denom
        return self.project_manifold(res)

    def project_manifold(self, x: np.ndarray) -> np.ndarray:
        """Projects points into interior of ball ||x|| < 1 / sqrt(c)."""
        max_norm = (1.0 - self.eps) / np.sqrt(self.c)
        norm = np.linalg.norm(x)
        if norm >= max_norm:
            return x * (max_norm / (norm + 1e-12))
        return x

    def inner_product(self, x: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
        lambda_x = self.conformal_factor(x)
        return float((lambda_x ** 2) * np.dot(u, v))

    def distance(self, x: np.ndarray, y: np.ndarray) -> float:
        """
        Hyperbolic geodesic distance:
            d_B(x, y) = (1 / sqrt(c)) * arcosh(1 + 2c||x - y||^2 / ((1 - c||x||^2)(1 - c||y||^2)))
        """
        x = self.project_manifold(x)
        y = self.project_manifold(y)
        diff_sq = float(np.sum((x - y) ** 2))
        if diff_sq < 1e-16:
            return 0.0
            
        x_norm_sq = float(np.sum(x ** 2))
        y_norm_sq = float(np.sum(y ** 2))

        denom = (1.0 - self.c * x_norm_sq) * (1.0 - self.c * y_norm_sq)
        denom = max(denom, self.eps)
        arg = 1.0 + 2.0 * self.c * diff_sq / denom
        arg = max(arg, 1.0)
        return float((1.0 / np.sqrt(self.c)) * np.arccosh(arg))

    def exp_map(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """
        Poincaré Exponential Map:
            Exp_x^c(v) = x ⊕_c ( tanh(sqrt(c) * lambda_c(x) * ||v|| / 2) * (v / (sqrt(c) * ||v||)) )
        """
        v_norm = np.linalg.norm(v)
        if v_norm < self.eps:
            return x
        lambda_x = self.conformal_factor(x)
        scale = np.tanh(np.sqrt(self.c) * lambda_x * v_norm / 2.0) / (np.sqrt(self.c) * v_norm)
        tangent_disp = scale * v
        return self.mobius_add(x, tangent_disp)

    def log_map(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Poincaré Logarithmic Map:
            Log_x^c(y) = (2 / (sqrt(c) * lambda_c(x))) * artanh(sqrt(c) * ||-x ⊕_c y||) * (-x ⊕_c y / ||-x ⊕_c y||)
        """
        diff = self.mobius_add(-x, y)
        diff_norm = np.linalg.norm(diff)
        if diff_norm < self.eps:
            return np.zeros_like(x)
        lambda_x = self.conformal_factor(x)
        arg = min(np.sqrt(self.c) * diff_norm, 1.0 - self.eps)
        scale = (2.0 / (np.sqrt(self.c) * lambda_x)) * np.arctanh(arg) / diff_norm
        return scale * diff

    def project_tangent(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        return v


class Hypersphere(RiemannianManifold):
    """
    Spherical Manifold S^n = {x in R^{n+1} : ||x||_2 = 1} with constant positive curvature +1.
    """

    def __init__(self, eps: float = 1e-7) -> None:
        self.eps = float(eps)

    def project_manifold(self, x: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(x)
        if norm < self.eps:
            res = np.zeros_like(x)
            res[0] = 1.0
            return res
        return x / norm

    def inner_product(self, x: np.ndarray, u: np.ndarray, v: np.ndarray) -> float:
        return float(np.dot(u, v))

    def distance(self, x: np.ndarray, y: np.ndarray) -> float:
        x = self.project_manifold(x)
        y = self.project_manifold(y)
        inner = np.clip(float(np.dot(x, y)), -1.0, 1.0)
        return float(np.arccos(inner))

    def project_tangent(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Tangent space T_x S^n = {v in R^{n+1} : <x, v> = 0}."""
        x = self.project_manifold(x)
        return v - np.dot(x, v) * x

    def exp_map(self, x: np.ndarray, v: np.ndarray) -> np.ndarray:
        x = self.project_manifold(x)
        v_tan = self.project_tangent(x, v)
        v_norm = np.linalg.norm(v_tan)
        if v_norm < self.eps:
            return x
        return np.cos(v_norm) * x + np.sin(v_norm) * (v_tan / v_norm)

    def log_map(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        x = self.project_manifold(x)
        y = self.project_manifold(y)
        inner = np.clip(float(np.dot(x, y)), -1.0, 1.0)
        theta = np.arccos(inner)
        if theta < self.eps:
            return np.zeros_like(x)
        v = y - inner * x
        v_norm = np.linalg.norm(v)
        if v_norm < self.eps:
            return np.zeros_like(x)
        return (theta / v_norm) * v
