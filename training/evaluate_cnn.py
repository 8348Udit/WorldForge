from pathlib import Path
import csv
import numpy as np
import torch
from skimage.metrics import structural_similarity
from data.dataloader import create_dataloaders
from models.cnn_world_model import CNNWorldModel


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint = torch.load(
        "checkpoints/cnn_baseline_best.pth",
        map_location=device,
        weights_only=False
    )

    model = CNNWorldModel().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, loader = create_dataloaders(batch_size=4, image_size=128)

    names = {0: "LEFT", 1: "RIGHT", 2: "FORWARD"}
    results = []

    with torch.no_grad():
        for current, actions, actual in loader:
            predicted = model(current.to(device), actions.to(device)).cpu()

            for i in range(len(actions)):
                actual_img = actual[i].numpy().transpose(1, 2, 0)
                predicted_img = predicted[i].numpy().transpose(1, 2, 0)

                mse = float(np.mean((actual_img - predicted_img) ** 2))
                psnr = float(10 * np.log10(1.0 / max(mse, 1e-12)))
                ssim = float(structural_similarity(
                    actual_img, predicted_img,
                    channel_axis=2, data_range=1.0
                ))

                results.append({
                    "action": names[int(actions[i])],
                    "mse": mse,
                    "psnr": psnr,
                    "ssim": ssim
                })

    output = Path("results")
    output.mkdir(exist_ok=True)

    with (output / "day10_evaluation.csv").open("w", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["action", "mse", "psnr", "ssim"]
        )
        writer.writeheader()
        writer.writerows(results)

    print("Validation samples:", len(results))
    print("Mean MSE:", np.mean([r["mse"] for r in results]))
    print("Mean PSNR:", np.mean([r["psnr"] for r in results]))
    print("Mean SSIM:", np.mean([r["ssim"] for r in results]))

    for action in names.values():
        selected = [r for r in results if r["action"] == action]
        if selected:
            print(
                action,
                "Samples:", len(selected),
                "MSE:", np.mean([r["mse"] for r in selected]),
                "PSNR:", np.mean([r["psnr"] for r in selected]),
                "SSIM:", np.mean([r["ssim"] for r in selected])
            )

    print("Evaluation CSV: results/day10_evaluation.csv")


if __name__ == "__main__":
    main()
