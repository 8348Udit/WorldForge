
import numpy as np
from environment.worldforge_env import WorldForgeEnv

def test_layouts():
    for layout_id in range(3):
        env = WorldForgeEnv(layout_id=layout_id)
        env.reset(seed=42)

        first_frame = env.render().copy()
        env.reset(seed=42)
        second_frame = env.render().copy()

        assert np.array_equal(first_frame, second_frame)
        assert first_frame.shape == (256, 256, 3)

        env.close()

    print("PASS: All three layouts and reproducible resets")


def test_actions():
    actions = [0, 1, 2]

    for action in actions:
        env = WorldForgeEnv(layout_id=0)
        env.reset(seed=42)

        current_frame = env.render().copy()
        env.step(action)
        next_frame = env.render().copy()

        assert not np.array_equal(current_frame, next_frame)

        env.close()

    print("PASS: Left, right and forward actions")


def test_collision():
    env = WorldForgeEnv(layout_id=0)
    env.reset(seed=42)

    env.agent_pos = (2, 2)
    env.agent_dir = 0

    env.step(2)

    assert tuple(env.agent_pos) == (2, 2)

    env.close()

    print("PASS: Wall collision")


def test_goal():
    env = WorldForgeEnv(layout_id=0)
    env.reset(seed=42)

    env.agent_pos = (5, 6)
    env.agent_dir = 0

    _, reward, terminated, truncated, _ = env.step(2)

    assert terminated
    assert not truncated
    assert reward > 0

    env.close()

    print("PASS: Goal interaction")


if __name__ == "__main__":
    test_layouts()
    test_actions()
    test_collision()
    test_goal()

    print("\nAll WorldForge environment tests passed.")
