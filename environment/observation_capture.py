import os
import json
from PIL import Image
from environment.worldforge_env import WorldForgeEnv

OUTPUT_DIR = "datasets/raw/day4_state_sequences"

ACTIONS = [
    ("right", 1),
    ("forward", 2),
    ("forward", 2),
    ("left", 0),
    ("forward", 2)
]


def capture_observations():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    metadata = []

    for layout_id in range(3):
        layout_dir = f"{OUTPUT_DIR}/layout_{layout_id}"
        os.makedirs(layout_dir, exist_ok=True)

        env = WorldForgeEnv(layout_id=layout_id)
        env.reset(seed=42)

        for state_index in range(6):
            frame = env.render()

            Image.fromarray(frame).save(
                f"{layout_dir}/state_{state_index:02d}.png"
            )

            metadata.append({
                "layout_id": layout_id,
                "state_index": state_index,
                "agent_position": [int(x) for x in env.agent_pos],
                "agent_direction": int(env.agent_dir),
                "rgb_shape": list(frame.shape),
                "highlight": bool(env.highlight),
                "see_through_walls": bool(env.see_through_walls)
            })

            if state_index < len(ACTIONS):
                _, _, terminated, truncated, _ = env.step(
                    ACTIONS[state_index][1]
                )

                if terminated or truncated:
                    env.close()
                    raise RuntimeError("Unexpected episode termination.")

        env.close()

    with open(f"{OUTPUT_DIR}/metadata.json", "w") as file:
        json.dump(metadata, file, indent=4)

    print("Observation capture completed.")
    print("Layouts:", 3)
    print("States per layout:", 6)
    print("Total observations:", len(metadata))


if __name__ == "__main__":
    capture_observations()
