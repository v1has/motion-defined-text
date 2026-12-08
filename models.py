"""All learned models take raw B,T,H,W video and return B,H,W logits."""
import torch
from torch import nn


def head(channels):
    return nn.Sequential(nn.Conv2d(channels, 24, 3, padding=1), nn.SiLU(),
                         nn.Conv2d(24, 4, 3, padding=1), nn.PixelShuffle(2))


class StaticCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 24, 5, stride=2, padding=2), nn.SiLU(),
                                 nn.Conv2d(24, 24, 3, padding=1), nn.SiLU(), head(24))

    def forward(self, x):
        return self.net(x[:, :1]*2-1).squeeze(1)


class VideoCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 20, (2, 5, 5), stride=(1, 2, 2), padding=(0, 2, 2)), nn.SiLU(),
            nn.Conv3d(20, 16, (2, 3, 3), padding=(0, 1, 1)), nn.SiLU())
        self.decode = head(16)

    def forward(self, x):
        # A three-frame receptive field. Extend only short prefixes at the end.
        if x.shape[1] < 3:
            x = torch.cat((x, x[:, -1:].expand(-1, 3-x.shape[1], -1, -1)), dim=1)
        features = self.features(x.unsqueeze(1)*2-1).mean(dim=2)
        return self.decode(features).squeeze(1)


class RecurrentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv2d(1, 12, 5, stride=2, padding=2), nn.Tanh())
        self.channels = 10
        self.gates = nn.Conv2d(12 + self.channels, 4*self.channels, 3, padding=1)
        self.decode = head(self.channels)

    def forward(self, x):
        batch, steps, h, w = x.shape
        encoded = self.encode(x.reshape(-1, 1, h, w)*2-1).unflatten(0, (batch, steps))
        hidden = encoded.new_zeros(batch, self.channels, h//2, w//2)
        cell = torch.zeros_like(hidden)
        for frame in encoded.unbind(1):
            i, f, o, candidate = self.gates(torch.cat((frame, hidden), 1)).chunk(4, 1)
            cell = f.sigmoid()*cell + i.sigmoid()*candidate.tanh()
            hidden = o.sigmoid()*cell.tanh()
        return self.decode(hidden).squeeze(1)


MODELS = {"static": StaticCNN, "cnn3d": VideoCNN, "convlstm": RecurrentCNN}
