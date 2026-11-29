"""Experimental reader using all native pixels in each 4 × 4 patch."""
import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F


def native_rgb(path):
    with Image.open(path) as image:
        return torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255


class NativeReader(nn.Module):
    def __init__(self, materials, coordinate_sizes=None):
        super().__init__()
        self.position_channels = 3 if coordinate_sizes is None else sum(coordinate_sizes)
        self.stem = nn.Sequential(nn.Conv2d(50, 32, 3, padding=1), nn.ReLU())
        self.context = nn.Sequential(nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(64, 64, 3, padding=1), nn.ReLU())
        self.head = nn.Sequential(nn.Conv2d(96, 32, 3, padding=1), nn.ReLU(),
                                  nn.Conv2d(32, materials + 3 + self.position_channels, 1))

    def forward(self, rgb):
        patches = F.pixel_unshuffle(rgb, 4)
        h, w = patches.shape[-2:]
        y, x = torch.meshgrid(torch.linspace(-1, 1, h, device=rgb.device),
                              torch.linspace(-1, 1, w, device=rgb.device), indexing="ij")
        xy = torch.stack((x, y)).expand(len(rgb), -1, -1, -1)
        local = self.stem(torch.cat((patches, xy), 1))
        context = self.context(F.avg_pool2d(local, 4))
        context = F.interpolate(context, size=(h, w), mode="bilinear", align_corners=False)
        values = self.head(torch.cat((local, context), 1))
        position_start = values.shape[1] - self.position_channels - 2
        return values[:, :position_start], values[:, position_start:-2], values[:, -2:]
