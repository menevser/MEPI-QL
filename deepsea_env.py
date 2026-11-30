"""DeepSea (Osband et al., 2020; bsuite benchmark)."""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

class DeepSeaEnv(gym.Env):
    """Osband et al. DeepSea hard-exploration MDP, as a tabular gym env."""

    def __init__(
        self,
        size=20,
        move_cost=None,
        goal_reward=1.0,
        max_steps=None,
        random_start=False,

        seed=0,
    ):
        super().__init__()
        if size < 2:
            raise ValueError(f"size must be >= 2, got {size}")
        self.size = int(size)
        self.move_cost = float(0.01 / self.size) if move_cost is None else float(move_cost)
        self.goal_reward = float(goal_reward)

        self.max_steps = int(self.size) if max_steps is None else int(max_steps)
        self.random_start = random_start

        self._terminal = self.size * self.size
        self.nS = self.size * self.size + 1
        self.nA = 2

        self.observation_space = spaces.Discrete(self.nS)
        self.action_space = spaces.Discrete(self.nA)

        _construct_rng = np.random.default_rng(seed)
        self.action_mapping = _construct_rng.integers(0, 2, size=(self.size, self.size))

        self._rng = np.random.default_rng(seed)
        self._step_count = 0
        self._state = self.encode(0, 0)

        self.P = self._build_exact_model()

    def encode(self, row, col):
        return int(row * self.size + col)

    def decode(self, s):
        if s == self._terminal:
            return -1, -1
        return int(s // self.size), int(s % self.size)

    def _build_exact_model(self):
        P = {s: {a: [] for a in range(self.nA)} for s in range(self.nS)}

        for a in range(self.nA):
            P[self._terminal][a] = [(1.0, self._terminal, 0.0, True)]
        for s in range(self.nS - 1):
            row, col = self.decode(s)
            for a in range(self.nA):
                right_action = int(self.action_mapping[row, col])
                goes_right = (a == right_action)
                if goes_right:
                    new_col = min(col + 1, self.size - 1)
                    step_r = -self.move_cost
                else:
                    new_col = max(col - 1, 0)
                    step_r = 0.0
                new_row = row + 1
                if new_row >= self.size:
                    reward = step_r + (self.goal_reward if new_col == self.size - 1 else 0.0)
                    P[s][a] = [(1.0, self._terminal, reward, True)]
                else:
                    s2 = self.encode(new_row, new_col)
                    P[s][a] = [(1.0, s2, step_r, False)]
        return P

    def transition_tensors(self):
        """Exact (M[s,s',a], R[s,a]) -- deterministic DeepSea, so M is 0/1."""
        M = np.zeros((self.nS, self.nS, self.nA))
        R = np.zeros((self.nS, self.nA))
        for s in range(self.nS):
            for a in range(self.nA):
                for pr, s2, r, _ in self.P[s][a]:
                    M[s, s2, a] += pr
                    R[s, a] += pr * r
        return M, R

    def reset(self, seed=None, options=None, random_start=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        use_random = self.random_start if random_start is None else random_start
        if use_random:

            r = int(self._rng.integers(0, self.size))
            c = int(self._rng.integers(0, r + 1))
            self._state = self.encode(r, c)
            self._step_count = r
        else:
            self._state = self.encode(0, 0)
            self._step_count = 0
        return self._state, {}

    def step(self, action):
        if self._state == self._terminal:
            return self._terminal, 0.0, True, False, {"terminal": True}

        _, s2, reward, terminated = self.P[self._state][int(action)][0]
        self._state = s2
        self._step_count += 1
        truncated = (self._step_count >= self.max_steps) and not terminated
        row, col = self.decode(s2)
        info = {"row": row, "col": col, "terminal": bool(terminated)}
        return s2, float(reward), bool(terminated), bool(truncated), info
