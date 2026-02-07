"""
Register Grid World environments with Gymnasium.
Import this module before using the environments.
"""

import gymnasium as gym
from cliffwalking import CliffWalkingEnv


def register_cliffwalking_envs():
    """Register all Cliffwalking environment variants."""

    gym.register(
        id="CliffWalking-v2",
        entry_point="cliffwalking:CliffWalkingEnv",
		max_episode_steps=20,
        kwargs={
            "is_slippery": False,
        }
    )
    gym.register(
        id="CliffWalking-slippery-v2",
        entry_point="cliffwalking:CliffWalkingEnv",
		max_episode_steps=20,
        kwargs={
            "is_slippery": True,
        }
    )

# Auto-register default environments when this module is imported
try:
    register_cliffwalking_envs()
    print("Cliffwalking environments registered successfully!")
except gym.error.Error:
    # Already registered
    pass
