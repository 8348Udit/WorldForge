
import torch
from data.dataloader import create_dataloaders


def validate_loader(loader, expected_samples, image_size, name):
    total_samples = 0

    for current, action, next_frame in loader:
        assert current.shape == next_frame.shape
        assert current.ndim == 4
        assert current.shape[1:] == (3, image_size, image_size)
        assert action.shape == (current.shape[0],)

        assert current.dtype == torch.float32
        assert next_frame.dtype == torch.float32
        assert action.dtype == torch.long

        assert torch.isfinite(current).all()
        assert torch.isfinite(next_frame).all()

        assert current.min() >= 0
        assert current.max() <= 1
        assert next_frame.min() >= 0
        assert next_frame.max() <= 1

        assert torch.all((action >= 0) & (action <= 2))

        total_samples += current.shape[0]

    assert total_samples == expected_samples

    print(f"{name}: {total_samples} samples passed")
    print(f"{name}: {len(loader)} batches passed")


def main():
    for image_size in [128, 256]:
        print(f"\nTesting image size: {image_size}x{image_size}")

        train_loader, validation_loader = create_dataloaders(
            batch_size=4,
            image_size=image_size
        )

        assert len(train_loader.dataset) == 10
        assert len(validation_loader.dataset) == 6
        assert len(train_loader) == 3
        assert len(validation_loader) == 2

        validate_loader(
            train_loader, 10, image_size, "Training"
        )

        validate_loader(
            validation_loader, 6, image_size, "Validation"
        )

    print("\nALL WORLDFORGE PREPROCESSING TESTS PASSED.")


if __name__ == "__main__":
    main()
