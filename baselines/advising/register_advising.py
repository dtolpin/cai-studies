"""
Register Academic Advising environments with Gymnasium.
Import this module before using the environments.
"""

import gymnasium as gym
from advising import AcademicAdvisingEnv


def register_advising_envs():
    """Register all Grid World environment variants."""

    gym.register(
        id="AcademicAdvising-1-v0",
        entry_point="advising:AcademicAdvisingEnv",
        kwargs={
            "courses": [
                "CS11",
                "CS12",
                "CS21",
                "CS22",
                "CS31",
                "CS32",
                "CS41",
                "CS42",
                "CS51",
                "CS52",
            ],
            "prerequisites": {
                0: [2, 4, 5, 6, 7],
                1: [2, 3, 8],
                2: [3, 4],
                3: [5, 6, 9],
                4: [7, 9],
                6: [8],
            },
            "requirements": [2, 3, 6],
            "max_nondef_actions": 1,
            "horizon": 40,
        },
    )

    gym.register(
        id="AcademicAdvising-3-v0",
        entry_point="advising:AcademicAdvisingEnv",
        kwargs={
            "courses": [
                "CS11",
                "CS12",
                "CS13",
                "CS21",
                "CS22",
                "CS23",
                "CS31",
                "CS32",
                "CS33",
                "CS41",
                "CS42",
                "CS43",
                "CS51",
                "CS52",
                "CS53",
            ],
            "prerequisites": {
                0: [4, 5, 6, 7, 8, 11],
                1: [3, 6, 9, 10, 11],
                10: [13],
                13: [14],
                2: [4, 8],
                4: [5, 7, 10, 11],
                5: [7],
                6: [12],
                8: [12, 14],
            },
            "requirements": [1, 2, 6, 9],
            "max_nondef_actions": 1,
            "horizon": 40,
        },
    )

    gym.register(
        id="AcademicAdvising-5-v0",
        entry_point="advising:AcademicAdvisingEnv",
        kwargs={
            "courses": [
                "CS11",
                "CS12",
                "CS13",
                "CS14",
                "CS21",
                "CS22",
                "CS23",
                "CS24",
                "CS31",
                "CS32",
                "CS33",
                "CS34",
                "CS41",
                "CS42",
                "CS43",
                "CS44",
                "CS51",
                "CS52",
                "CS53",
                "CS54",
            ],
            "prerequisites": {
                0: [4, 5, 7, 16],
                1: [4, 7],
                11: [18],
                12: [14, 16],
                13: [15],
                16: [18],
                17: [19],
                2: [4, 8, 10],
                3: [5, 6, 9, 17],
                4: [7, 10, 13, 14],
                5: [8, 9, 11, 15],
                6: [13],
                7: [9, 11],
                8: [12],
                9: [12, 13],
            },
            "requirements": [1, 3, 4, 10, 11, 13, 14, 18],
            "max_nondef_actions": 1,
            "horizon": 40,
        },
    )


# Auto-register default environments when this module is imported
try:
    register_advising_envs()
    print("Academic Advising environments registered successfully!")
except gym.error.Error:
    # Already registered
    pass
