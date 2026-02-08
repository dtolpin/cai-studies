import gymnasium as gym
from gymnasium import spaces
import numpy as np

MOVE_COST = -0.1
GOAL_REWARD = 10


class TriangleTireworldEnv(gym.Env):
    def __init__(self, roads, spares, start, goal, flat_prob=0.5):
        """
        TriangleTireworld for RL.
        - roads: Dict {node_index: [neighbor_indices]}
        - spares: List(node_index) (Initial spare locations)
        - flat_prob: Probability of a flat tire per move
        """
        super().__init__()
        self.roads = roads
        self.num_nodes = len(roads)
        self.start_spares = np.array(
            [node_index in spares for node_index in range(self.num_nodes)],
            dtype=np.float32)
        self.start = start
        self.goal = goal
        self.flat_prob = flat_prob

        # Action: Move to one of the potential neighbors
        self.max_neighbors = max(len(v) for v in roads.values())
        self.action_space = spaces.Discrete(self.max_neighbors)

        # Observation: [One-hot Loc (num_nodes)] + [Has Spare (1)] + [Spare Map (num_nodes)]
        obs_shape = self.num_nodes + 1 + self.num_nodes
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(obs_shape,), dtype=np.float32
        )

    def _get_obs(self):
        # 1. Location (One-hot)
        loc_one_hot = np.zeros(self.num_nodes, dtype=np.float32)
        loc_one_hot[self.node] = 1.0

        # 2. Inventory Bit
        inventory = np.array([1.0 if self.has_spare else 0.0], dtype=np.float32)

        return np.concatenate([loc_one_hot, inventory, self.spares])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.node = self.start
        self.spares = self.start_spares.copy()
        self.has_spare = False
        return self._get_obs(), {}

    def step(self, action):
        neighbors = self.roads[self.node]

        # Goal reached
        if self.node == self.goal:
            return self._get_obs(), 0, True, False, {"msg": "At Goal"}

        # Invalid Action Handling
        if action >= len(neighbors):
            # Penalty for trying to move to a non-existent neighbor
            return self._get_obs(), MOVE_COST, False, False, {"msg": "Invalid Move"}

        # Move to new location
        self.node = neighbors[action]

        # Probability of a Flat Tire
        if self.np_random.random() < self.flat_prob:
            if self.has_spare:
                self.has_spare = False
            else:
                # Dead End
                return self._get_obs(), MOVE_COST, True, False, {"msg": "Dead End"}

        # Pickup Spare Tire (if car is empty and node has one)
        if not self.has_spare and self.spares[self.node]:
            self.has_spare = True
            self.spares[self.node] = 0.0

        # Check Goal
        if self.node == self.goal:
            return self._get_obs(), GOAL_REWARD, True, False, {"msg": "Goal Reached"}

        # Step Penalty to encourage efficiency
        return self._get_obs(), MOVE_COST, False, False, {}
