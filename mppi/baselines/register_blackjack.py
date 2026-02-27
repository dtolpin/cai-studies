"""
Register Grid World environments with Gymnasium.
Import this module before using the environments.
"""

import gymnasium as gym
from blackjack import BlackjackEnv


def register_blackjack_envs():
    """Register all Blackjack environment variants."""

    gym.register(
        id="Blackjack-ff-v0",
        entry_point="blackjack:BlackjackEnv",
        max_episode_steps=12,
        kwargs={
            "sab": False,
            "natural": False,
        },
    )
    gym.register(
        id="Blackjack-ft-v0",
        entry_point="blackjack:BlackjackEnv",
        max_episode_steps=12,
        kwargs={
            "sab": False,
            "natural": True,
        },
    )
    gym.register(
        id="Blackjack-tf-v0",
        entry_point="blackjack:BlackjackEnv",
        max_episode_steps=12,
        kwargs={
            "sab": True,
            "natural": False,
        },
    )
    gym.register(
        id="Blackjack-tt-v0",
        entry_point="blackjack:BlackjackEnv",
        max_episode_steps=12,
        kwargs={
            "sab": True,
            "natural": True,
        },
    )


# Auto-register default environments when this module is imported
try:
    register_blackjack_envs()
    print("Blackjack environments registered successfully!")
except gym.error.Error:
    # Already registered
    pass
