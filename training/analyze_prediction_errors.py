import os
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt
from skimage.metrics import structural_similarity
from data.dataloader import create_dataloaders
from models.cnn_world_model import CNNWorldModel

device = torch.device("cpu")
checkpoint_path = "checkpoints/cnn_baseline_best.pth"
output_dir = "results/day11_error_analysis"

os.makedirs(output_dir, exist_ok=True)

train_loader, val_loader = create_dataloaders(
    dataset_dir="datasets/raw/day5_transitions",
    batch_size=1,
    image_size=128
)

checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

model = CNNWorldModel().to(device)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

action_names = {0: "LEFT", 1: "RIGHT", 2: "FORWARD"}
records = []

with torch.no_grad():
    for index, (current, action, target) in enumerate(val_loader):
        current = current.to(device)
        action = action.to(device)
        target = target.to(device)

        prediction = model(current, action)

        actual = target[0].permute(1, 2, 0).numpy()
        predicted = prediction[0].permute(1, 2, 0).numpy()

        difference = np.abs(actual - predicted)
        mse = float(np.mean((actual - predicted) ** 2))
        mae = float(np.mean(difference))
        psnr = float(10 * np.log10(1.0 / max(mse, 1e-12)))
        ssim = float(structural_similarity(
            actual,
            predicted,
            channel_axis=2,
            data_range=1.0
        ))

        action_id = int(action.item())

        records.append({
            "sample": index + 1,
            "action": action_names[action_id],
            "mse": mse,
            "mae": mae,
            "psnr": psnr,
            "ssim": ssim
        })

        fig, axes = plt.subplots(1, 4, figsize=(16, 4))

        axes[0].imshow(current[0].permute(1, 2, 0).numpy())
        axes[0].set_title("Current Frame")

        axes[1].imshow(actual)
        axes[1].set_title("Actual Next Frame")

        axes[2].imshow(predicted)
        axes[2].set_title("Predicted Next Frame")

        heatmap = difference.mean(axis=2)
        image = axes[3].imshow(heatmap, cmap="hot")
        axes[3].set_title("Prediction Error Heatmap")
        fig.colorbar(image, ax=axes[3], fraction=0.046)

        for axis in axes:
            axis.axis("off")

        fig.suptitle(
            f"Sample {index + 1} | Action: {action_names[action_id]} | MSE: {mse:.6f}"
        )

        fig.tight_layout()
        fig.savefig(
            f"{output_dir}/sample_{index + 1}_analysis.png",
            dpi=150
        )
        plt.close(fig)

csv_path = f"{output_dir}/prediction_error_metrics.csv"

with open(csv_path, "w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=records[0].keys())
    writer.writeheader()
    writer.writerows(records)

print("Prediction error analysis completed.")
print("Validation samples:", len(records))
print("Mean MSE:", np.mean([r["mse"] for r in records]))
print("Mean MAE:", np.mean([r["mae"] for r in records]))
print("Mean PSNR:", np.mean([r["psnr"] for r in records]))
print("Mean SSIM:", np.mean([r["ssim"] for r in records]))
print("CSV:", csv_path)
print("Visualizations:", output_dir)
