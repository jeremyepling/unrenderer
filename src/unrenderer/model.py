import numpy as np
from PIL import Image
import torch
from torch import nn


def image_tensor(path, size):
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(rgb)).permute(2, 0, 1).float() / 255


class Reader(nn.Module):
    """Dense baseline. Each image sample votes for its photographed block."""

    def __init__(self, materials):
        super().__init__()
        self.local = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.context = nn.AdaptiveAvgPool2d(1)
        self.output = nn.Sequential(nn.Conv2d(66, 64, 1), nn.ReLU(),
                                    nn.Conv2d(64, materials + 1 + 3, 1))

    def forward(self, rgb):
        local = self.local(rgb)
        h, w = rgb.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=rgb.device),
                              torch.linspace(-1, 1, w, device=rgb.device), indexing="ij")
        xy = torch.stack((x, y)).expand(len(rgb), -1, -1, -1)
        values = self.output(torch.cat((local, self.context(local).expand_as(local), xy), 1))
        return values[:, :-3], values[:, -3:]
