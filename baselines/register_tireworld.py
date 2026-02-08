import gymnasium as gym
from tireworld import TriangleTireworldEnv

"""
Register Triangle Tireworld environments with Gymnasium.
Import this module before using the environments.
"""

def register_tireworld_envs():
    gym.register(
        id="TriangleTireworld-0-v0",
        entry_point="tireworld:TriangleTireworldEnv",
        kwargs={
            "adj_list": {
                0: [1, 3],
                1: [2, 4],
                2: [],
                3: [1, 5],
                4: [2],
                5: [4]
            }, 
            "spare_tires": [3, 4, 5],
            "start_node": 0,
            "goal_node": 2,
            "flat_prob": 0.4
        },
        max_episode_steps=40
    )


# Auto-register default environments when this module is imported
try:
    register_tireworld_envs()
    print("Triangle Tireworld environments registered successfully!")
except gym.error.Error:
    # Already registered
    pass
