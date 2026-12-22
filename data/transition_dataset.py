
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class WorldForgeTransitionDataset(Dataset):

    def __init__(self, dataset_dir, layout_ids=None, image_size=128):
        self.dataset_dir = Path(dataset_dir)
        self.image_size = image_size

        if not isinstance(image_size, int) or image_size <= 0:
            raise ValueError("image_size must be a positive integer.")

        metadata_path = self.dataset_dir / "metadata.json"

        if not metadata_path.exists():
            raise FileNotFoundError(metadata_path)

        with metadata_path.open("r") as file:
            all_records = json.load(file)

        if layout_ids is None:
            self.records = all_records
        else:
            layout_ids = set(layout_ids)
            self.records = [
                record for record in all_records
                if record["layout_id"] in layout_ids
            ]

        if not self.records:
            raise ValueError("No transition records found.")

    def __len__(self):
        return len(self.records)

    def load_image(self, path):
        with Image.open(path) as image:
            image = image.convert("RGB")
            image = image.resize(
                (self.image_size, self.image_size),
                resample=Image.Resampling.BILINEAR
            )
            array = np.array(image, dtype=np.float32, copy=True) / 255.0

        return torch.from_numpy(array).permute(2, 0, 1).contiguous()

    def __getitem__(self, index):
        record = self.records[index]

        layout_dir = self.dataset_dir / f"layout_{record['layout_id']}"
        sample_id = record["sample_id"]

        current_path = layout_dir / f"{sample_id}_current.png"
        next_path = layout_dir / f"{sample_id}_next.png"

        current_frame = self.load_image(current_path)
        next_frame = self.load_image(next_path)

        action = torch.tensor(record["action_id"], dtype=torch.long)

        return current_frame, action, next_frame
