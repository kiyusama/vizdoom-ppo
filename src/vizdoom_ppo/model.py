import torch
import torch.nn as nn

HIDDEN_SIZE = 512


class ActorCriticCNN(nn.Module):
    def __init__(self, num_frames, act_dim, width, height):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(num_frames, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # ダミーデータでconv出力のサイズを測定
        with torch.no_grad():
            dummy = torch.zeros(1, num_frames, width, height)
            conv_out_size = self.conv(dummy).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(conv_out_size, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
        )

        self.actor = nn.Linear(HIDDEN_SIZE, act_dim)
        self.critic = nn.Linear(HIDDEN_SIZE, 1)

    def forward(self, obs):
        x = self.conv(obs)
        x = self.fc(x)
        logits = self.actor(x)
        value = self.critic(x)

        return logits, value
