"""
tabular_rl.py — Módulo de RL Tabular
Migrado desde TabularRL.jl — IPD446 UTFSM

El original Julia (TabularRL.jl/src/tabular_methods_overview_notebook.jl, ~6900
líneas) define un framework tabular completo. Aquí se reimplementa en Python/numpy
el NÚCLEO usado por los capítulos 3–8:

  * Entornos: TabularMDP, TabularMRP, GridworldState/Action, gridworlds.
  * Programación dinámica: policy_evaluation, policy_iteration, value_iteration
    (versiones v y q), ecuaciones de Bellman.
  * Utilidades: políticas aleatoria/greedy/ε-greedy, runepisode, random walk.

Diferencia clave con Julia: los índices son 0-based en Python (1-based en Julia).

Los métodos de Monte Carlo / TD / planning se declaran como API documentada y se
completan en la Etapa 2 a medida que los capítulos los requieren.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence
import numpy as np

# ───────────────────────────── Tipos base ──────────────────────────────


@dataclass(frozen=True)
class GridworldState:
    """Posición (x, y) en un gridworld. Julia: struct GridworldState."""
    x: int
    y: int


@dataclass(frozen=True)
class GridworldAction:
    """Desplazamiento (dx, dy). Julia: struct GridworldAction."""
    dx: int
    dy: int


# Acciones "torre" (arriba, abajo, derecha, izquierda) — Julia: rook_actions
rook_actions = (
    GridworldAction(0, 1),   # up
    GridworldAction(0, -1),  # down
    GridworldAction(1, 0),   # right
    GridworldAction(-1, 0),  # left
)


@dataclass
class TabularMDP:
    """MDP tabular finito.

    Julia: TabularMDP (states, actions, ptf, ...). Aquí se representa con:
      states:  lista de estados (hashables)
      actions: lista de acciones
      P:       P[s_idx, a_idx] -> lista de (prob, s'_idx, reward, done)
    Compatible con la interfaz clásica tipo Gym/Sutton-Barto.
    """
    states: Sequence
    actions: Sequence
    P: dict
    terminal_states: frozenset = field(default_factory=frozenset)

    def __post_init__(self):
        self.state_index = {s: i for i, s in enumerate(self.states)}
        self.action_index = {a: i for i, a in enumerate(self.actions)}

    @property
    def n_states(self) -> int:
        return len(self.states)

    @property
    def n_actions(self) -> int:
        return len(self.actions)


@dataclass
class TabularMRP:
    """Proceso de recompensa de Markov tabular (política ya fijada)."""
    states: Sequence
    P: dict  # P[s_idx] -> lista de (prob, s'_idx, reward, done)
    terminal_states: frozenset = field(default_factory=frozenset)

    @property
    def n_states(self) -> int:
        return len(self.states)


# ─────────────────────────── Programación dinámica ─────────────────────


def bellman_state_value(mdp: TabularMDP, s_idx: int, a_idx: int, V: np.ndarray, gamma: float) -> float:
    """Valor esperado de tomar la acción a en el estado s: sum_p p (r + γ V(s'))."""
    total = 0.0
    for prob, sp, r, done in mdp.P[s_idx, a_idx]:
        total += prob * (r + (0.0 if done else gamma * V[sp]))
    return total


def policy_evaluation_v(mdp: TabularMDP, policy: np.ndarray, gamma: float,
                        theta: float = 1e-6, max_iter: int = 10_000) -> np.ndarray:
    """Evalúa V^π para una política estocástica policy[s, a]. Devuelve V."""
    V = np.zeros(mdp.n_states, dtype=float)
    for _ in range(max_iter):
        delta = 0.0
        for s in range(mdp.n_states):
            if s in mdp.terminal_states:
                continue
            v = V[s]
            V[s] = sum(policy[s, a] * bellman_state_value(mdp, s, a, V, gamma)
                       for a in range(mdp.n_actions))
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V


def q_from_v(mdp: TabularMDP, V: np.ndarray, gamma: float) -> np.ndarray:
    """Calcula Q(s, a) a partir de V."""
    Q = np.zeros((mdp.n_states, mdp.n_actions))
    for s in range(mdp.n_states):
        for a in range(mdp.n_actions):
            Q[s, a] = bellman_state_value(mdp, s, a, V, gamma)
    return Q


def policy_iteration_v(mdp: TabularMDP, gamma: float, theta: float = 1e-6):
    """Iteración de política. Devuelve (policy_greedy, V)."""
    policy = np.ones((mdp.n_states, mdp.n_actions)) / mdp.n_actions
    while True:
        V = policy_evaluation_v(mdp, policy, gamma, theta)
        Q = q_from_v(mdp, V, gamma)
        new_policy = np.zeros_like(policy)
        stable = True
        for s in range(mdp.n_states):
            best = int(np.argmax(Q[s]))
            new_policy[s] = 0.0
            new_policy[s, best] = 1.0
            if np.argmax(policy[s]) != best:
                stable = False
        policy = new_policy
        if stable:
            return policy, V


def value_iteration_v(mdp: TabularMDP, gamma: float, theta: float = 1e-6, max_iter: int = 10_000):
    """Iteración de valor. Devuelve (policy_greedy, V)."""
    V = np.zeros(mdp.n_states)
    for _ in range(max_iter):
        delta = 0.0
        for s in range(mdp.n_states):
            if s in mdp.terminal_states:
                continue
            v = V[s]
            V[s] = max(bellman_state_value(mdp, s, a, V, gamma) for a in range(mdp.n_actions))
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    Q = q_from_v(mdp, V, gamma)
    policy = np.zeros((mdp.n_states, mdp.n_actions))
    for s in range(mdp.n_states):
        policy[s, int(np.argmax(Q[s]))] = 1.0
    return policy, V


# ───────────────────────────── Políticas ───────────────────────────────


def make_random_policy(mdp: TabularMDP) -> np.ndarray:
    """Política uniforme aleatoria."""
    return np.ones((mdp.n_states, mdp.n_actions)) / mdp.n_actions


def make_greedy_policy(Q: np.ndarray) -> np.ndarray:
    """Política greedy respecto a Q."""
    policy = np.zeros_like(Q)
    for s in range(Q.shape[0]):
        policy[s, int(np.argmax(Q[s]))] = 1.0
    return policy


def make_epsilon_greedy_policy(Q: np.ndarray, epsilon: float) -> np.ndarray:
    """Política ε-greedy respecto a Q."""
    n_a = Q.shape[1]
    policy = np.full_like(Q, epsilon / n_a)
    for s in range(Q.shape[0]):
        policy[s, int(np.argmax(Q[s]))] += 1.0 - epsilon
    return policy


def sample_action(policy: np.ndarray, s_idx: int, rng: Optional[np.random.Generator] = None) -> int:
    rng = rng or np.random.default_rng()
    return int(rng.choice(policy.shape[1], p=policy[s_idx]))


# ─────────────────────────── Gridworlds ─────────────────────────────────


def make_deterministic_gridworld(width: int = 5, height: int = 5,
                                  goals=None, step_reward: float = -1.0):
    """Gridworld determinista con acciones tipo torre.

    Por defecto: cuadrícula width×height, recompensa -1 por paso, estados meta
    absorbentes con recompensa 0. Réplica del gridworld clásico (Ejemplo 4.1
    de Sutton & Barto cuando width=height=4 y goals en esquinas).
    """
    if goals is None:
        goals = {GridworldState(0, 0), GridworldState(width - 1, height - 1)}
    states = [GridworldState(x, y) for x in range(width) for y in range(height)]
    idx = {s: i for i, s in enumerate(states)}
    terminal = frozenset(idx[g] for g in goals)
    P = {}
    for s in states:
        si = idx[s]
        for ai, a in enumerate(rook_actions):
            if s in goals:
                P[si, ai] = [(1.0, si, 0.0, True)]
                continue
            nx, ny = s.x + a.dx, s.y + a.dy
            if not (0 <= nx < width and 0 <= ny < height):
                nx, ny = s.x, s.y  # rebote contra la pared
            sp = idx[GridworldState(nx, ny)]
            done = GridworldState(nx, ny) in goals
            r = 0.0 if done else step_reward
            P[si, ai] = [(1.0, sp, r, done)]
    return TabularMDP(states, list(rook_actions), P, terminal)


def make_stochastic_gridworld(width: int = 5, height: int = 5, goals=None,
                              step_reward: float = -1.0, slip: float = 0.2):
    """Como make_deterministic_gridworld pero con probabilidad `slip` de que la
    acción resulte en un movimiento aleatorio uniforme."""
    det = make_deterministic_gridworld(width, height, goals, step_reward)
    n_a = det.n_actions
    P = {}
    for (si, ai), outcomes in det.P.items():
        if si in det.terminal_states:
            P[si, ai] = outcomes
            continue
        merged = {}
        for a2 in range(n_a):
            p = (1 - slip) + slip / n_a if a2 == ai else slip / n_a
            for prob, sp, r, done in det.P[si, a2]:
                key = (sp, r, done)
                merged[key] = merged.get(key, 0.0) + p * prob
        P[si, ai] = [(p, sp, r, done) for (sp, r, done), p in merged.items()]
    return TabularMDP(det.states, det.actions, P, det.terminal_states)


def create_random_walk_distribution(n_states: int, left_reward: float = -1.0,
                                    right_reward: float = 1.0) -> TabularMRP:
    """Random walk de Sutton & Barto (Ejemplo 6.2): n_states no terminales en
    línea, dos terminales en los extremos. Devuelve un TabularMRP."""
    # Estados 0..n_states-1 son no terminales; -1 (izq) y n_states (der) terminales.
    total = n_states + 2
    left_term, right_term = 0, total - 1
    P = {}
    for s in range(total):
        if s in (left_term, right_term):
            P[s] = [(1.0, s, 0.0, True)]
            continue
        left = s - 1
        right = s + 1
        r_left = left_reward if left == left_term else 0.0
        r_right = right_reward if right == right_term else 0.0
        P[s] = [(0.5, left, r_left, left == left_term),
                (0.5, right, r_right, right == right_term)]
    return TabularMRP(list(range(total)), P, frozenset({left_term, right_term}))


def mrp_evaluation(mrp: TabularMRP, gamma: float, theta: float = 1e-8,
                   max_iter: int = 100_000) -> np.ndarray:
    """Evaluación iterativa del valor de un MRP."""
    V = np.zeros(mrp.n_states)
    for _ in range(max_iter):
        delta = 0.0
        for s in range(mrp.n_states):
            if s in mrp.terminal_states:
                continue
            v = V[s]
            V[s] = sum(prob * (r + (0.0 if done else gamma * V[sp]))
                       for prob, sp, r, done in mrp.P[s])
            delta = max(delta, abs(v - V[s]))
        if delta < theta:
            break
    return V


def runepisode(mdp: TabularMDP, policy: np.ndarray, start: Optional[int] = None,
               max_steps: int = 10_000, rng: Optional[np.random.Generator] = None):
    """Genera un episodio siguiendo `policy`. Devuelve (states, actions, rewards)."""
    rng = rng or np.random.default_rng()
    s = start if start is not None else int(rng.integers(mdp.n_states))
    states, actions, rewards = [], [], []
    for _ in range(max_steps):
        if s in mdp.terminal_states:
            break
        a = sample_action(policy, s, rng)
        prob, sp, r, done = _sample_transition(mdp.P[s, a], rng)
        states.append(s); actions.append(a); rewards.append(r)
        s = sp
        if done:
            break
    return states, actions, rewards


def _sample_transition(outcomes, rng):
    probs = np.array([o[0] for o in outcomes])
    i = int(rng.choice(len(outcomes), p=probs / probs.sum()))
    return outcomes[i]


# ──────────────────── API pendiente (Etapa 2) ──────────────────────────
# Monte Carlo, TD y planning se implementarán junto con sus capítulos.
_STAGE2_API = [
    "monte_carlo_prediction", "monte_carlo_control", "monte_carlo_control_es",
    "monte_carlo_control_epsilon_soft", "monte_carlo_off_policy_control",
    "td0_prediction", "sarsa", "expected_sarsa", "q_learning",
    "double_q_learning", "monte_carlo_tree_search",
]


def __getattr__(name):
    if name in _STAGE2_API:
        raise NotImplementedError(
            f"{name}: pendiente de implementación (Etapa 2). "
            f"Ver TabularRL.jl original en _julia_original/modules/."
        )
    raise AttributeError(name)
