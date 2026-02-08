import gymnasium as gym
from gymnasium import spaces
import numpy as np

MOVE_COST = -0.1
GOAL_REWARD = 10


class TriangleTireworldEnv(gym.Env):
    def __init__(self, adj_list, spare_tires, start_node, goal_node, flat_prob=0.5):
        """
        TriangleTireworld for RL.
        - adj_list: Dict {node_index: [neighbor_indices]}
        - spare_tires: List(node_index) (Initial spare locations)
        - flat_prob: Probability of a flat tire per move
        """
        super().__init__()
        self.adj_list = adj_list
        self.num_nodes = len(adj_list)
        self.initial_spares = np.array(
            [node_index in spare_tires for node_index in range(self.num_nodes)],
            dtype=np.float32)
        self.start_node = start_node
        self.goal_node = goal_node
        self.flat_prob = flat_prob

        # Action: Move to one of the potential neighbors
        self.max_neighbors = max(len(v) for v in adj_list.values())
        self.action_space = spaces.Discrete(self.max_neighbors)

        # Observation: [One-hot Loc (num_nodes)] + [Has Spare (1)] + [Spare Map (num_nodes)]
        obs_shape = self.num_nodes + 1 + self.num_nodes
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(obs_shape,), dtype=np.float32
        )

    def _get_obs(self):
        # 1. Location (One-hot)
        loc_one_hot = np.zeros(self.num_nodes, dtype=np.float32)
        loc_one_hot[self.current_loc] = 1.0

        # 2. Inventory Bit
        inventory = np.array([1.0 if self.has_spare else 0.0], dtype=np.float32)

        return np.concatenate([loc_one_hot, inventory, self.current_spares])

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_loc = self.start_node
        self.has_spare = False
        self.current_spares = self.initial_spares.copy()
        return self._get_obs(), {}

    def step(self, action):
        neighbors = self.adj_list[self.current_loc]

        # Goal reached
        if self.current_loc == self.goal_node:
            return self._get_obs(), 0, True, False, {"msg": "At Goal"}

        # Invalid Action Handling
        if action >= len(neighbors):
            # Penalty for trying to move to a non-existent neighbor
            return self._get_obs(), MOVE_COST, False, False, {"msg": "Invalid Move"}

        # Move to new location
        self.current_loc = neighbors[action]

        # Probability of a Flat Tire
        if self.np_random.random() < self.flat_prob:
            if self.has_spare:
                self.has_spare = False
            else:
                # Dead End
                return self._get_obs(), MOVE_COST, True, False, {"msg": "Dead End"}

        # Pickup Spare Tire (if car is empty and node has one)
        if not self.has_spare and self.current_spares[self.current_loc]:
            self.has_spare = True
            self.current_spares[self.current_loc] = 0.0

        # Check Goal
        if self.current_loc == self.goal_node:
            return self._get_obs(), GOAL_REWARD, True, False, {"msg": "Goal Reached"}

        # Step Penalty to encourage efficiency
        return self._get_obs(), MOVE_COST, False, False, {}
