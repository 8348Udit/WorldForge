
import torch
import torch.nn as nn


class CNNEncoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.network(x)


class CNNDecoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.ConvTranspose2d(264, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),

            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.network(x)


class CNNWorldModel(nn.Module):

    def __init__(self, num_actions=3, action_embedding_dim=8):
        super().__init__()

        self.encoder = CNNEncoder()

        self.action_embedding = nn.Embedding(
            num_actions,
            action_embedding_dim
        )

        self.decoder = CNNDecoder()

    def forward(self, current_frame, action):
        features = self.encoder(current_frame)

        action_features = self.action_embedding(action)
        action_features = action_features.unsqueeze(-1).unsqueeze(-1)

        action_features = action_features.expand(
            -1,
            -1,
            features.shape[2],
            features.shape[3]
        )

        fused_features = torch.cat(
            [features, action_features],
            dim=1
        )

        predicted_frame = self.decoder(fused_features)

        return predicted_frame
