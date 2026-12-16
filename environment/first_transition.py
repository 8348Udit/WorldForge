import gymnasium as gym
import minigrid
from pathlib import Path
from PIL import Image
import json

def capture_transition():
    output_dir = Path("datasets/raw/generated")
    output_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make(
        "MiniGrid-Empty-5x5-v0",
        render_mode="rgb_array"
    )

    observation, info = env.reset(seed=42)
    current_frame = env.render().copy()

    action = env.unwrapped.actions.forward
    next_observation, reward, terminated, truncated, info = env.step(action)
    next_frame = env.render().copy()

    Image.fromarray(current_frame).save(output_dir / "current_frame.png")
    Image.fromarray(next_frame).save(output_dir / "next_frame.png")

    metadata = {
        "environment": "MiniGrid-Empty-5x5-v0",
        "action_id": int(action),
        "action_name": "forward",
        "current_frame_shape": list(current_frame.shape),
        "next_frame_shape": list(next_frame.shape),
        "reward": float(reward),
        "terminated": bool(terminated),
        "truncated": bool(truncated)
    }

    with open(output_dir / "metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    env.close()
    print("WorldForge transition generated successfully.")
    print(metadata)

if __name__ == "__main__":
    capture_transition()
