# Gymnasium environment for a simplified two-road signalized junction used to test tabular Q-learning.
from __future__ import annotations

from typing import Any

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class ToyJunctionEnv(gym.Env):
    """Two-road toy intersection with capped queues, configurable/shifting arrivals, and 1-tick switch dead time."""

    metadata = {"render_modes": []}

    # Initializes state/action spaces, arrival probabilities, queue cap, and episode length.
    # Capping queues at 10 keeps the state space small (11 x 11 x 2 = 242 states) for tabular Q-learning.
    def __init__(
        self,
        arrival_probs: tuple[float, float] = (0.55, 0.15),
        shift_halfway: bool = True,
        shifted_arrival_probs: tuple[float, float] = (0.15, 0.55),
        max_queue: int = 10,
        episode_length: int = 200,
    ) -> None:
        super().__init__()
        self.arrival_probs = arrival_probs
        self.shift_halfway = shift_halfway
        self.shifted_arrival_probs = shifted_arrival_probs
        self.max_queue = max_queue
        self.episode_length = episode_length

        # Observation: [queue_road_a (0..10), queue_road_b (0..10), active_green_road (0 or 1)].
        self.observation_space = spaces.MultiDiscrete(
            [max_queue + 1, max_queue + 1, 2]
        )
        # Action: 0 = keep current green road, 1 = switch green to the other road (1-tick dead time).
        self.action_space = spaces.Discrete(2)

        self.queue_a = 0
        self.queue_b = 0
        self.green_road = 0
        self.tick = 0

    # Packages the current queue lengths and active green road into a NumPy observation array.
    # Returning int64 matches Gymnasium's MultiDiscrete validation expectations.
    def _get_obs(self) -> np.ndarray:
        return np.array([self.queue_a, self.queue_b, self.green_road], dtype=np.int64)

    # Returns the active (p_a, p_b) arrival probabilities for the current tick.
    # Supports a halfway demand shift so policies must adapt when the busy road flips.
    def _current_arrival_probs(self) -> tuple[float, float]:
        if self.shift_halfway and self.tick >= self.episode_length // 2:
            return self.shifted_arrival_probs
        return self.arrival_probs

    # Resets queues, active green road, and tick counter, and seeds Gymnasium's RNG if given.
    # Using super().reset(seed=seed) ensures reproducible arrivals across episodes and evaluations.
    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.queue_a = 0
        self.queue_b = 0
        self.green_road = 0
        self.tick = 0
        return self._get_obs(), {}

    # Advances the toy junction by one tick: keep/switch signal, serve 1 car if kept, then sample arrivals.
    # Switching costs 1 dead-time tick where no car departs, penalizing excessive rapid switching.
    def step(
        self, action: int
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}; expected 0 (keep) or 1 (switch).")

        # Action 1 switches the light and incurs 1 tick of clearance dead time (no car leaves).
        # Action 0 keeps the light green and lets 1 queued car depart from the active road.
        if action == 1:
            self.green_road = 1 - self.green_road
        else:
            if self.green_road == 0 and self.queue_a > 0:
                self.queue_a -= 1
            elif self.green_road == 1 and self.queue_b > 0:
                self.queue_b -= 1

        # Sample random arrivals for roads A and B using the seeded RNG, capped at max_queue.
        p_a, p_b = self._current_arrival_probs()
        if self.np_random.random() < p_a:
            self.queue_a = min(self.max_queue, self.queue_a + 1)
        if self.np_random.random() < p_b:
            self.queue_b = min(self.max_queue, self.queue_b + 1)

        # Reward penalizes total queued cars so the agent minimizes congestion on both roads.
        reward = float(-(self.queue_a + self.queue_b))
        self.tick += 1

        terminated = False
        truncated = self.tick >= self.episode_length
        return self._get_obs(), reward, terminated, truncated, {}
