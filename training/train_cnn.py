import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from data.dataloader import create_dataloaders
from models.cnn_world_model import CNNWorldModel


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train() if training else model.eval()

    total_loss = 0.0
    total_samples = 0

    with torch.set_grad_enabled(training):
        for current_frame, action, next_frame in loader:
            current_frame = current_frame.to(device)
            action = action.to(device)
            next_frame = next_frame.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            predicted_frame = model(current_frame, action)
            loss = criterion(predicted_frame, next_frame)

            if training:
                loss.backward()
                optimizer.step()

            batch_size = current_frame.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size

    return total_loss / total_samples


def main():
    set_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    epochs = 30
    learning_rate = 0.001
    batch_size = 4
    image_size = 128

    train_loader, validation_loader = create_dataloaders(
        batch_size=batch_size,
        image_size=image_size
    )

    model = CNNWorldModel().to(device)
    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    checkpoint_dir = Path("checkpoints")
    results_dir = Path("results")

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / "cnn_baseline_best.pth"
    history_path = results_dir / "day9_training_history.csv"

    best_validation_loss = float("inf")
    history = []

    print("Device:", device)
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(validation_loader.dataset))
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(validation_loader))
    print("Epochs:", epochs)
    print("Learning rate:", learning_rate)
    print("\nStarting training...\n")

    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(
            model, train_loader, criterion, device, optimizer
        )

        validation_loss = run_epoch(
            model, validation_loader, criterion, device
        )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "validation_loss": validation_loss
        })

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "image_size": image_size,
                "learning_rate": learning_rate
            }, checkpoint_path)

        print(
            f"Epoch [{epoch:02d}/{epochs}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Validation Loss: {validation_loss:.6f}"
        )

    with history_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["epoch", "train_loss", "validation_loss"]
        )
        writer.writeheader()
        writer.writerows(history)

    print("\nTraining completed.")
    print("Best validation loss:", best_validation_loss)
    print("Best checkpoint:", checkpoint_path)
    print("Training history:", history_path)


if __name__ == "__main__":
    main()
