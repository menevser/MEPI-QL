import gymnasium as gym
import numpy as np

import deepsea_env
from gymnasium.envs.toy_text.frozen_lake import generate_random_map

_BUILTIN_MAPS = {"4x4", "8x8"}

def make_frozenlake_env(map_name="8x8", is_slippery=True, success_rate=0.7,
                         reward_schedule=(1, -0.2, 0), desc=None, map_seed=2024,
                         frozen_prob=0.8, max_episode_steps=None):
    """Build a FrozenLake-v1 environment instance (mirrors the commented-out block above)."""
    if desc is None and map_name not in _BUILTIN_MAPS:
        size = int(map_name.split("x")[0])
        desc = generate_random_map(size=size, p=frozen_prob, seed=map_seed)

    extra = {} if max_episode_steps is None else {"max_episode_steps": int(max_episode_steps)}
    return gym.make(
        'FrozenLake-v1',
        desc=desc,
        map_name=map_name,
        is_slippery=is_slippery,
        success_rate=success_rate,
        reward_schedule=reward_schedule,
        **extra,
    )

def make_taxi_env(is_rainy=True, fickle_passenger=True,
                   rainy_probability=0.8, fickle_probability=0.3):
    """Taxi-v4 (Dietterich 2000; is_rainy/fickle_passenger added in gymnasium v1.2.0/v1.3.0 to align with Dietterich's Section 7.1 stochastic variants)."""
    return gym.make(
        'Taxi-v4',
        is_rainy=is_rainy,
        rainy_probability=rainy_probability,
        fickle_passenger=fickle_passenger,
        fickle_probability=fickle_probability,
    )

def make_deepsea_env(size=20, seed=0, move_cost=None, goal_reward=1.0,
                     max_steps=None, random_start=False):
    """DeepSea (Osband et al., 2020; bsuite)."""
    return deepsea_env.DeepSeaEnv(
        size=size,
        move_cost=move_cost,
        goal_reward=goal_reward,
        max_steps=max_steps,
        random_start=random_start,
        seed=seed,
    )

from collections import deque as _deque

def bfs_goal_distance(env):
    """Per-state (row-major, matching env.observation_space indexing) BFS shortest-path distance to the goal cell, treating hole cells as impassable."""
    desc = env.unwrapped.desc
    nrow, ncol = env.unwrapped.nrow, env.unwrapped.ncol
    grid = [bytes(desc[r]).decode() for r in range(nrow)]

    goal_rc = None
    for r in range(nrow):
        for c in range(ncol):
            if grid[r][c] == 'G':
                goal_rc = (r, c)
    if goal_rc is None:
        raise ValueError("map has no 'G' (goal) cell")

    dist = [[None] * ncol for _ in range(nrow)]
    dist[goal_rc[0]][goal_rc[1]] = 0
    q = _deque([goal_rc])
    while q:
        r, c = q.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < nrow and 0 <= nc < ncol and grid[nr][nc] != 'H' and dist[nr][nc] is None:
                dist[nr][nc] = dist[r][c] + 1
                q.append((nr, nc))

    max_dist = max(d for row in dist for d in row if d is not None)
    flat = np.empty(nrow * ncol, dtype=np.float64)
    for r in range(nrow):
        for c in range(ncol):
            flat[r * ncol + c] = dist[r][c] if dist[r][c] is not None else max_dist + 1
    return flat, max_dist

class PotentialShapingWrapper(gym.Wrapper):
    """Adds F(s,a,s') = gamma*phi(s') - phi(s) to every step's reward, where phi(s) = -scale * bfs_goal_distance(s) / max_dist (phi(terminal) = 0 by convention, whether the terminal is the goal or a hole..."""

    def __init__(self, env, gamma, scale=1.0):
        super().__init__(env)
        dist, max_dist = bfs_goal_distance(env)
        self._phi = -scale * dist / max_dist
        self.gamma = gamma

    def step(self, action):
        s = self.unwrapped.s
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated:
            shaped = reward - self._phi[s]
        else:
            shaped = reward + self.gamma * self._phi[obs] - self._phi[s]
        return obs, shaped, terminated, truncated, info

def wrap_with_bfs_shaping(env, gamma, scale=1.0):
    """Convenience wrapper -- see PotentialShapingWrapper."""
    return PotentialShapingWrapper(env, gamma=gamma, scale=scale)

def compute_optimal_q_table(env, gamma=0.90, theta=1e-12):
    """Solution"""
    nS = env.observation_space.n
    nA = env.action_space.n

    V = np.zeros(nS)

    while True:
        delta = 0
        for s in range(nS):
            v_old = V[s]

            action_values = np.zeros(nA)
            for a in range(nA):
                transitions = env.unwrapped.P[s][a]

                q_sa = 0.0
                for prob, next_state, reward, terminated in transitions:
                    future_value = gamma * V[next_state] * (1 - int(terminated))
                    q_sa += prob * (reward + future_value)

                action_values[a] = q_sa

            V[s] = np.max(action_values)
            delta = max(delta, abs(v_old - V[s]))

        if delta < theta:
            break

    Q_star = np.zeros((nS, nA))
    for s in range(nS):
        for a in range(nA):
            transitions = env.unwrapped.P[s][a]
            for prob, next_state, reward, terminated in transitions:
                future_value = gamma * V[next_state] * (1 - int(terminated))
                Q_star[s, a] += prob * (reward + future_value)

    return Q_star

class Params:
    def __init__(self, env=None):
        env = environment if env is None else env
        self.state_size = env.observation_space.n
        self.action_size = env.action_space.n

        self.learning_rate_0 = 0.9
        self.epsilon_0 = 1.0

        self.learning_rate = self.learning_rate_0
        self.epsilon = self.epsilon_0
        self.gamma = 0.90

        self.epsilon_decay = 0.999
        self.epsilon_min = 0.01

        self.learning_rate_c = 0.001
        self.learning_rate_min = 0.001

        self.seed = 0

    def update(self, episode):
        "decay epsilon and alpha"

        new_epsilon = self.epsilon_0 * (self.epsilon_decay ** episode)
        self.epsilon = max(self.epsilon_min, new_epsilon)

        new_alpha = self.learning_rate_0 / (1.0 + self.learning_rate_c * episode)
        self.learning_rate = max(self.learning_rate_min, new_alpha)
