import os
import json
import gymnasium as gym
import minigrid
from PIL import Image

OUTPUT_DIR = "datasets/raw/day2_action_comparison"

ACTIONS = {
    "left": 0,
    "right": 1,
    "forward": 2
}

def generate_transitions():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metadata = []

    for action_name, action_id in ACTIONS.items():
        env = gym.make(
            "MiniGrid-Empty-5x5-v0",
            render_mode="rgb_array"
        )

        env.reset(seed=42)

        current_frame = env.render()
        initial_position = [int(x) for x in env.unwrapped.agent_pos]
        initial_direction = int(env.unwrapped.agent_dir)

        _, reward, terminated, truncated, _ = env.step(action_id)

        next_frame = env.render()
        next_position = [int(x) for x in env.unwrapped.agent_pos]
        next_direction = int(env.unwrapped.agent_dir)

        Image.fromarray(current_frame).save(
            f"{OUTPUT_DIR}/{action_name}_current.png"
        )

        Image.fromarray(next_frame).save(
            f"{OUTPUT_DIR}/{action_name}_next.png"
        )

        metadata.append({
            "action": action_name,
            "action_id": action_id,
            "initial_position": initial_position,
            "next_position": next_position,
            "initial_direction": initial_direction,
            "next_direction": next_direction,
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated)
        })

        env.close()

    with open(f"{OUTPUT_DIR}/metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("Action-conditioned transitions generated:", len(metadata))
    print("Output directory:", OUTPUT_DIR)

if __name__ == "__main__":
    generate_transitions()
