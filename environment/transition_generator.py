
import os
import json
import shutil
from PIL import Image
from environment.worldforge_env import WorldForgeEnv

OUTPUT_DIR = "datasets/raw/day5_transitions"

LAYOUT_ACTIONS = {
    0: [("right", 1), ("forward", 2), ("forward", 2),
        ("left", 0), ("forward", 2), ("forward", 2)],
    1: [("right", 1), ("forward", 2),
        ("left", 0), ("forward", 2)],
    2: [("right", 1), ("forward", 2), ("forward", 2),
        ("forward", 2), ("left", 0), ("forward", 2)]
}


def generate_transitions():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for layout_id in LAYOUT_ACTIONS:
        folder = os.path.join(OUTPUT_DIR, f"layout_{layout_id}")
        if os.path.isdir(folder):
            shutil.rmtree(folder)

    metadata_path = os.path.join(OUTPUT_DIR, "metadata.json")
    if os.path.exists(metadata_path):
        os.remove(metadata_path)

    metadata = []

    for layout_id, actions in LAYOUT_ACTIONS.items():
        layout_dir = os.path.join(OUTPUT_DIR, f"layout_{layout_id}")
        os.makedirs(layout_dir, exist_ok=True)

        env = WorldForgeEnv(
            layout_id=layout_id,
            render_mode="rgb_array"
        )

        try:
            env.reset(seed=42)

            for step_index, (action_name, action_id) in enumerate(actions):
                current_frame = env.render()
                current_position = [int(x) for x in env.agent_pos]
                current_direction = int(env.agent_dir)

                _, reward, terminated, truncated, _ = env.step(action_id)

                next_frame = env.render()
                next_position = [int(x) for x in env.agent_pos]
                next_direction = int(env.agent_dir)

                sample_id = f"layout_{layout_id}_transition_{step_index:02d}"

                current_path = os.path.join(
                    layout_dir, f"{sample_id}_current.png"
                )
                next_path = os.path.join(
                    layout_dir, f"{sample_id}_next.png"
                )

                Image.fromarray(current_frame).save(current_path)
                Image.fromarray(next_frame).save(next_path)

                metadata.append({
                    "sample_id": sample_id,
                    "layout_id": layout_id,
                    "step_index": step_index,
                    "action_name": action_name,
                    "action_id": action_id,
                    "current_position": current_position,
                    "next_position": next_position,
                    "current_direction": current_direction,
                    "next_direction": next_direction,
                    "blocked": action_name == "forward" and current_position == next_position,
                    "reward": float(reward),
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "frame_shape": list(current_frame.shape)
                })

                if terminated or truncated:
                    break

        finally:
            env.close()

    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)

    total_images = len(metadata) * 2

    print("Transition generation completed.")
    print("Total transitions:", len(metadata))
    print("Total RGB images:", total_images)

    for layout_id in LAYOUT_ACTIONS:
        count = sum(
            record["layout_id"] == layout_id
            for record in metadata
        )
        print(f"Layout {layout_id}: {count} transitions")

    print(
        "Blocked forward actions:",
        sum(record["blocked"] for record in metadata)
    )


if __name__ == "__main__":
    generate_transitions()
