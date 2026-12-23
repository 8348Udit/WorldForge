import torch
from models.cnn_world_model import CNNWorldModel


def test_cnn_world_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CNNWorldModel().to(device)

    model.eval()

    for batch_size in [1, 4]:
        current_frame = torch.rand(batch_size, 3, 128, 128, device=device)
        action = torch.tensor(
            [0, 1, 2, 0][:batch_size],
            dtype=torch.long,
            device=device
        )

        with torch.no_grad():
            predicted_frame = model(current_frame, action)

        assert predicted_frame.shape == current_frame.shape
        assert torch.isfinite(predicted_frame).all()
        assert predicted_frame.min() >= 0
        assert predicted_frame.max() <= 1

        print(f"PASS: Batch size {batch_size}")

    model.train()
    current_frame = torch.rand(4, 3, 128, 128, device=device)
    action = torch.tensor([0, 1, 2, 0], dtype=torch.long, device=device)

    predicted_frame = model(current_frame, action)
    loss = predicted_frame.mean()
    loss.backward()

    gradients_exist = any(
        parameter.grad is not None
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    assert gradients_exist
    assert all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    )

    print("PASS: Backpropagation and gradients")
    print("Device:", device)
    print("All CNN model tests passed.")


if __name__ == "__main__":
    test_cnn_world_model()
