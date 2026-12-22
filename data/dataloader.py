
from torch.utils.data import DataLoader
from data.transition_dataset import WorldForgeTransitionDataset


def create_dataloaders(
    dataset_dir="datasets/raw/day5_transitions",
    batch_size=4,
    num_workers=0,
    image_size=128
):
    train_dataset = WorldForgeTransitionDataset(
        dataset_dir,
        layout_ids=[0, 1],
        image_size=image_size
    )

    validation_dataset = WorldForgeTransitionDataset(
        dataset_dir,
        layout_ids=[2],
        image_size=image_size
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=False
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        drop_last=False
    )

    return train_loader, validation_loader
