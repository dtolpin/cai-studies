"""
Register Grid World environments with Gymnasium.
Import this module before using the environments.
"""

import gymnasium as gym
from blackjack import BlackjackEnv


def register_blackjack_envs():
    """Register all Blackjack environment variants."""

    gym.register(
        id="BlackJack-ff-v0",
        entry_point="blackjack:BlackjackEnv",
        kwargs={
            "sab": False,
            "natural": False,
        }
    )
    gym.register(
        id="BlackJack-ft-v0",
        entry_point="blackjack:BlackjackEnv",
        kwargs={
            "sab": False,
            "natural": True,
        }
    )
    gym.register(
        id="BlackJack-tf-v0",
        entry_point="blackjack:BlackjackEnv",
        kwargs={
            "sab": True,
            "natural": False,
        }
    )
    gym.register(
        id="BlackJack-tt-v0",
        entry_point="blackjack:BlackjackEnv",
        kwargs={
            "sab": True,
            "natural": True,
        }
    )

# Auto-register default environments when this module is imported
try:
    register_blackjack_envs()
    print("Blackjack environments registered successfully!")
except gym.error.Error:
    # Already registered
    pass
