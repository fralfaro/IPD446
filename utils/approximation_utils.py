"""
approximation_utils.py — Utilidades de aproximación de funciones
Migrado desde ApproximationUtils.jl — IPD446 UTFSM

El original Julia reexporta TabularRL + FCANN (red neuronal propia) +
NVIDIALibraries (CUDA/GPU) + SparseArrays + LinearAlgebra + Transducers.

En Python el equivalente natural es numpy (y, para redes neuronales,
pytorch/keras si el capítulo lo requiere). Este módulo provee las piezas de
aproximación LINEAL usadas por los capítulos 9–11; los componentes de red
neuronal con GPU (FCANN/CUDA) se abordan en la Etapa 2 con el backend que
corresponda.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np

# Reexport del núcleo tabular para paridad con Julia (@reexport using TabularRL)
from .tabular_rl import *  # noqa: F401,F403


@dataclass
class LinearApproximator:
    """Aproximador lineal v(s, w) = w · x(s).

    features: función estado -> vector de características (np.ndarray).
    """
    features: Callable
    n_features: int

    def __post_init__(self):
        self.w = np.zeros(self.n_features)

    def value(self, state) -> float:
        return float(self.w @ self.features(state))

    def grad(self, state) -> np.ndarray:
        # Para un aproximador lineal, ∇_w v = x(s)
        return self.features(state)


def state_aggregation_features(n_states: int, n_groups: int) -> Callable:
    """Codificación one-hot por grupos (state aggregation). Sutton & Barto 9.3."""
    group_size = int(np.ceil(n_states / n_groups))

    def features(s: int) -> np.ndarray:
        x = np.zeros(n_groups)
        x[min(s // group_size, n_groups - 1)] = 1.0
        return x

    return features


def polynomial_features(order: int, n_dims: int = 1) -> Callable:
    """Base polinomial (Sutton & Barto 9.5.1)."""
    def features(s) -> np.ndarray:
        s = np.atleast_1d(np.asarray(s, dtype=float))
        return np.array([np.prod(s ** np.array(exps))
                         for exps in _exponent_tuples(order, n_dims)])
    return features


def fourier_features(order: int, n_dims: int = 1) -> Callable:
    """Base de Fourier coseno (Sutton & Barto 9.5.2)."""
    def features(s) -> np.ndarray:
        s = np.atleast_1d(np.asarray(s, dtype=float))
        return np.array([np.cos(np.pi * (np.array(c) @ s))
                         for c in _exponent_tuples(order, n_dims)])
    return features


def _exponent_tuples(order: int, n_dims: int):
    from itertools import product
    return list(product(range(order + 1), repeat=n_dims))


# ── Componentes con GPU / red neuronal (FCANN) — Etapa 2 ────────────────
_STAGE2_API = ["fcann_predict", "cuda_allocate", "device_allocate"]


def __getattr__(name):
    if name in _STAGE2_API:
        raise NotImplementedError(
            f"{name}: componente GPU/FCANN — pendiente (Etapa 2). "
            f"En Python usar numpy o un backend NN (pytorch/keras)."
        )
    raise AttributeError(name)
