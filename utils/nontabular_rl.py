"""
nontabular_rl.py — RL con aproximación de funciones (no tabular)
Migrado desde NonTabularRL.jl — IPD446 UTFSM

Nota sobre el original: NonTabularRL.jl no tiene código propio "suelto"; su
fuente son directamente los notebooks de los Capítulos 09 y 10, e importa
ApproximationUtils. Por eso aquí se reexporta approximation_utils y se ofrecen
los algoritmos de predicción/control con gradiente usados por los capítulos
9–11. Las implementaciones concretas se completan en la Etapa 2 junto a cada
capítulo.
"""
from __future__ import annotations

import numpy as np

from .approximation_utils import *  # noqa: F401,F403
from .approximation_utils import LinearApproximator


def gradient_monte_carlo_estimation(mrp, approximator: LinearApproximator,
                                    gamma: float, n_episodes: int, alpha: float,
                                    episode_source=None, rng=None):
    """Gradient Monte Carlo para predicción de valor (Sutton & Barto 9.3).

    approximator: LinearApproximator (u otro con .value/.grad/.w).
    episode_source(rng) -> lista de (state, reward); si None, se muestrea del mrp.
    """
    rng = rng or np.random.default_rng()
    for _ in range(n_episodes):
        traj = episode_source(rng) if episode_source else _sample_mrp_episode(mrp, rng)
        G = 0.0
        for state, reward in reversed(traj):
            G = reward + gamma * G
            approximator.w += alpha * (G - approximator.value(state)) * approximator.grad(state)
    return approximator


def semi_gradient_td0_estimation(mrp, approximator: LinearApproximator,
                                 gamma: float, n_episodes: int, alpha: float,
                                 episode_source=None, rng=None):
    """TD(0) semi-gradiente para predicción de valor (Sutton & Barto 9.3)."""
    rng = rng or np.random.default_rng()
    for _ in range(n_episodes):
        traj = episode_source(rng) if episode_source else _sample_mrp_episode(mrp, rng)
        for t in range(len(traj) - 1):
            s, r = traj[t]
            s_next, _ = traj[t + 1]
            target = r + gamma * approximator.value(s_next)
            approximator.w += alpha * (target - approximator.value(s)) * approximator.grad(s)
    return approximator


def _sample_mrp_episode(mrp, rng):
    """Muestrea un episodio de un TabularMRP -> [(state, reward), ...]."""
    from .tabular_rl import _sample_transition
    s = int(rng.integers(mrp.n_states))
    while s in mrp.terminal_states:
        s = int(rng.integers(mrp.n_states))
    traj = []
    for _ in range(10_000):
        prob, sp, r, done = _sample_transition(mrp.P[s], rng)
        traj.append((s, r))
        s = sp
        if done:
            traj.append((s, 0.0))
            break
    return traj


_STAGE2_API = [
    "run_linear_semi_gradient_sarsa", "run_fcann_semi_gradient_sarsa",
    "run_linear_gradient_monte_carlo_control", "run_linear_differential_semi_gradient_sarsa",
]


def __getattr__(name):
    if name in _STAGE2_API:
        raise NotImplementedError(
            f"{name}: control con aproximación — pendiente (Etapa 2)."
        )
    raise AttributeError(name)
