"""3D residual U-Net with deep supervision, in plain PyTorch."""

import torch
import torch.nn as nn

from ..config import plan_strides


def conv_norm(i, o, stride=1, k=3):
    return nn.Sequential(nn.Conv3d(i, o, k, stride, k // 2, bias=False), nn.InstanceNorm3d(o, affine=True))


class ResBlock(nn.Module):
    def __init__(self, i, o, stride=1):
        super().__init__()
        self.a, self.b = conv_norm(i, o, stride), conv_norm(o, o)
        same = i == o and stride in (1, (1, 1, 1))
        self.skip = nn.Identity() if same else conv_norm(i, o, stride, k=1)
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.b(self.act(self.a(x))) + self.skip(x))


class ResUNet3D(nn.Module):
    def __init__(self, in_ch, out_ch, strides, base=32, max_width=320):
        super().__init__()
        strides = [tuple(s) for s in strides]
        w = [min(base * 2**i, max_width) for i in range(len(strides) + 1)]
        self.stem = ResBlock(in_ch, w[0])
        self.down = nn.ModuleList(ResBlock(w[i], w[i + 1], s) for i, s in enumerate(strides))
        self.up = nn.ModuleList(nn.ConvTranspose3d(w[i + 1], w[i], s, s) for i, s in enumerate(strides))
        self.dec = nn.ModuleList(ResBlock(2 * w[i], w[i]) for i in range(len(strides)))
        # Output at full resolution plus two coarser ones, which guide the deeper layers in training.
        self.heads = nn.ModuleList(nn.Conv3d(w[i], out_ch, 1) for i in range(min(3, len(strides))))

    def forward(self, x):
        skips = [self.stem(x)]
        for d in self.down:
            skips.append(d(skips[-1]))
        x, outs = skips.pop(), {}
        for i in reversed(range(len(self.up))):
            x = self.dec[i](torch.cat([self.up[i](x), skips[i]], 1))
            if i < len(self.heads):
                outs[i] = self.heads[i](x)
        return [outs[i] for i in sorted(outs)] if self.training else outs[0]


def build_model(cfg):
    strides = plan_strides(cfg["patch"], cfg["spacing"] or [1, 1, 1])
    return ResUNet3D(len(cfg["channels"]), len(cfg["regions"]), strides, cfg["base_width"], cfg["max_width"])
