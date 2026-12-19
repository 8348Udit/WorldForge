
import gymnasium as gym
import numpy as np
from minigrid.minigrid_env import MiniGridEnv
from minigrid.core.grid import Grid
from minigrid.core.world_object import Wall, Goal
from minigrid.core.mission import MissionSpace


class WorldForgeEnv(MiniGridEnv):

    def __init__(self, layout_id=0, render_mode="rgb_array"):
        self.layout_id = layout_id

        mission_space = MissionSpace(
            mission_func=lambda: "reach the green goal"
        )

        super().__init__(
            mission_space=mission_space,
            width=8,
            height=8,
            max_steps=100,
            render_mode=render_mode,
            highlight=False
        )

    def _gen_grid(self, width, height):
        self.grid = Grid(width, height)
        self.grid.wall_rect(0, 0, width, height)

        layouts = {
            0: [(3, 2), (3, 3), (3, 4), (5, 4)],
            1: [(2, 2), (3, 2), (4, 2), (4, 4)],
            2: [(2, 4), (3, 4), (4, 4), (5, 2)]
        }

        obstacles = layouts[self.layout_id]

        for x, y in obstacles:
            self.grid.set(x, y, Wall())

        self.goal_position = (6, 6)
        self.put_obj(Goal(), *self.goal_position)

        self.agent_pos = (1, 1)
        self.agent_dir = 0

        self.mission = "reach the green goal"


if __name__ == "__main__":
    env = WorldForgeEnv(layout_id=0)
    observation, info = env.reset(seed=42)

    frame = env.render()

    print("WorldForge custom environment created.")
    print("Observation shape:", observation["image"].shape)
    print("Agent position:", tuple(env.agent_pos))
    print("Goal position:", env.goal_position)
    print("Grid size:", env.grid.width, "x", env.grid.height)
    print("Rendered frame shape:", frame.shape)

    env.close()
