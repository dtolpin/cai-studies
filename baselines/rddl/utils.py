"""
utils.py - RDDL environment wrapper for CleanRL compatibility
"""

import gymnasium as gym
import numpy as np
from pyRDDLGym import RDDLEnv
from typing import Dict


class RDDLWrapper(gym.Env):
    """Wrapper to make pyRDDLGym compatible with CleanRL implementations."""
    
    def __init__(self, domain_file: str, instance_file: str):
        """
        Args:
            domain_file: Path to domain.rddl
            instance_file: Path to instance.rddl
        """
        self.env = RDDLEnv(domain=domain_file, instance=instance_file)
        self._setup_spaces()
        
    def _setup_spaces(self):
        """Setup observation and action spaces compatible with Gym."""
        # Get a sample observation to determine space
        obs, _ = self.env.reset()
        
        # Print observation structure for debugging
        print("\nObservation structure:")
        for key in sorted(obs.keys()):
            val = obs[key]
            if isinstance(val, (list, np.ndarray)):
                arr = np.array(val)
                print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}, sample={arr[:3] if len(arr) > 3 else arr}")
            else:
                print(f"  {key}: {type(val).__name__} = {val}")
        
        # Flatten observation dict to array
        self.obs_keys = sorted(obs.keys())
        obs_array = self._flatten_obs(obs)
        
        print(f"\nFlattened observation: shape={obs_array.shape}, dtype={obs_array.dtype}")
        print(f"Sample values: {obs_array[:10] if len(obs_array) > 10 else obs_array}")
        
        # Create observation space
        self.observation_space = gym.spaces.Box(
            low=0.0,
            high=1.0,
            shape=obs_array.shape,
            dtype=np.float32
        )
        
        # Get action space info
        action_space_info = self.env.action_space
        
        print(f"\nAction space from pyRDDLGym: {type(action_space_info).__name__}")
        
        # Handle Dict action space (native RDDL format)
        if isinstance(action_space_info, gym.spaces.Dict):
            self.action_keys = sorted(action_space_info.spaces.keys())
            print(f"Action keys: {self.action_keys}")
            
            # Print each action's space
            for key in self.action_keys:
                print(f"  {key}: {action_space_info.spaces[key]}")
            
            # Check for max-nondef-actions constraint
            max_nondef_actions = getattr(self.env.model, 'max_allowed_actions', None)
            print(f"max_allowed_actions: {max_nondef_actions}")
            
            n_actions = len(self.action_keys)
            
            # Convert to discrete action space based on constraint
            if max_nondef_actions is not None and max_nondef_actions < n_actions:
                # Enumerate all valid action combinations
                from itertools import combinations
                valid_actions = []
                
                # Add no-op (no actions)
                valid_actions.append(tuple([0] * n_actions))
                
                # Add all valid combinations up to max_nondef_actions
                for k in range(1, max_nondef_actions + 1):
                    for combo in combinations(range(n_actions), k):
                        action_vec = [0] * n_actions
                        for idx in combo:
                            action_vec[idx] = 1
                        valid_actions.append(tuple(action_vec))
                
                self.valid_actions = valid_actions
                self.action_space = gym.spaces.Discrete(len(valid_actions))
                self.is_max_k_actions = True
                
                print(f"\nConverted to Discrete({len(valid_actions)}) action space")
                print(f"  (max-nondef-actions={max_nondef_actions}, enumerating all valid combinations)")
                print(f"  Action 0: no-op")
                for i, action_vec in enumerate(valid_actions[1:], 1):
                    active = [self.action_keys[j] for j, v in enumerate(action_vec) if v == 1]
                    print(f"  Action {i}: {', '.join(active)}")
                    if i >= 5:  # Only show first few
                        if len(valid_actions) > 6:
                            print(f"  ... and {len(valid_actions) - 6} more")
                        break
            else:
                # No constraint or all actions can be taken
                self.valid_actions = None
                self.action_space = gym.spaces.MultiBinary(n_actions)
                self.is_max_k_actions = False
                print(f"\nUsing MultiBinary({n_actions}) action space")
        elif isinstance(action_space_info, gym.spaces.Box):
            self.action_keys = sorted(self.env.model.action_fluents.keys())
            max_nondef_actions = getattr(self.env.model, 'max_allowed_actions', None)
            
            if max_nondef_actions == 1 and len(self.action_keys) > 1:
                n_actions = len(self.action_keys)
                self.action_space = gym.spaces.Discrete(n_actions + 1)
                self.is_max_k_actions = True
                
                # Create valid actions for max-nondef-actions=1
                valid_actions = [tuple([0] * n_actions)]  # no-op
                for i in range(n_actions):
                    action_vec = [0] * n_actions
                    action_vec[i] = 1
                    valid_actions.append(tuple(action_vec))
                self.valid_actions = valid_actions
            else:
                self.action_space = action_space_info
                self.is_max_k_actions = False
                self.valid_actions = None
        elif isinstance(action_space_info, gym.spaces.Discrete):
            self.action_keys = sorted(self.env.model.action_fluents.keys())
            self.action_space = action_space_info
            self.is_max_k_actions = False
            self.valid_actions = None
        elif isinstance(action_space_info, gym.spaces.MultiDiscrete):
            self.action_keys = sorted(self.env.model.action_fluents.keys())
            self.action_space = action_space_info
            self.is_max_k_actions = False
            self.valid_actions = None
        else:
            raise ValueError(f"Unsupported action space type: {type(action_space_info)}")
    
    def _flatten_obs(self, obs: Dict) -> np.ndarray:
        """Convert RDDL observation dict to flat array."""
        values = []
        for key in self.obs_keys:
            val = obs[key]
            if isinstance(val, (list, np.ndarray)):
                # Convert boolean arrays to float (0.0 or 1.0)
                arr = np.array(val).flatten()
                if arr.dtype == bool:
                    arr = arr.astype(np.float32)
                values.extend(arr)
            else:
                # Convert individual boolean values to float
                if isinstance(val, (bool, np.bool_)):
                    values.append(float(val))
                else:
                    values.append(float(val))
        return np.array(values, dtype=np.float32)
    
    def _dict_to_action(self, action) -> Dict:
        """Convert array/int action to RDDL action dict."""
        action_dict = {}
        
        if self.is_max_k_actions and self.valid_actions is not None:
            # Use pre-enumerated valid actions
            action_idx = int(action)
            action_vec = self.valid_actions[action_idx]
            for i, key in enumerate(self.action_keys):
                action_dict[key] = int(action_vec[i])
        elif isinstance(self.action_space, gym.spaces.MultiBinary):
            # Binary actions for each key
            if not isinstance(action, (list, np.ndarray)):
                action = [action]
            for i, key in enumerate(self.action_keys):
                action_dict[key] = int(action[i]) if i < len(action) else 0
        elif isinstance(self.action_space, gym.spaces.Box):
            # Continuous actions
            if not isinstance(action, (list, np.ndarray)):
                action = [action]
            for i, key in enumerate(self.action_keys):
                action_dict[key] = float(action[i]) if i < len(action) else 0.0
        elif isinstance(self.action_space, gym.spaces.Discrete):
            # Single discrete action (shouldn't normally reach here with our setup)
            action_dict[self.action_keys[0]] = int(action)
        elif isinstance(self.action_space, gym.spaces.MultiDiscrete):
            # Multiple discrete actions
            if not isinstance(action, (list, np.ndarray)):
                action = [action]
            for i, key in enumerate(self.action_keys):
                action_dict[key] = int(action[i]) if i < len(action) else 0
        
        return action_dict
    
    def reset(self, seed=None, options=None):
        """Reset environment."""
        if seed is not None:
            np.random.seed(seed)
        
        obs, info = self.env.reset()
        return self._flatten_obs(obs), info
    
    def step(self, action):
        """Execute action and return transition."""
        action_dict = self._dict_to_action(action)
        obs, reward, terminated, truncated, info = self.env.step(action_dict)
        
        return (
            self._flatten_obs(obs),
            float(reward),
            terminated,
            truncated,
            info
        )
    
    def render(self):
        """Render environment if supported."""
        return self.env.render()
    
    def close(self):
        """Close environment."""
        self.env.close()
