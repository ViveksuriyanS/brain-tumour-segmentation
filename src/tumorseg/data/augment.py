"""Batched 3D augmentation that runs on the GPU."""

import numpy as np
import torch
import torch.nn.functional as F


def augment(x, y, spacing):
    """Random rotation, zoom, flips and intensity changes, on the GPU."""
    n, dev = x.shape[0], x.device
    ext = torch.tensor([d * s for d, s in zip(x.shape[2:], spacing)], device=dev, dtype=torch.float32)
    thin = max(spacing) / min(spacing) > 3
    theta, warp = torch.eye(3, 4, device=dev).repeat(n, 1, 1), False
    for b in range(n):
        if torch.rand(1).item() < 0.35:
            R, warp = torch.eye(3, device=dev), True
            axes = [int(np.argmax(spacing))] if thin else [0, 1, 2]
            for ax in axes:
                a = (torch.rand(1).item() - 0.5) * (np.pi / 3)
                i, j = [k for k in range(3) if k != ax]
                M = torch.eye(3, device=dev)
                M[i, i] = M[j, j] = float(np.cos(a))
                M[i, j], M[j, i] = -float(np.sin(a)), float(np.sin(a))
                R = R @ M
            R = R * (0.8 + 0.5 * torch.rand(1).item())
            R = R * ext[None, :] / ext[:, None]  # rotate in mm, not in stretched voxels
            theta[b, :, :3] = R.flip(0, 1)  # affine_grid wants z,y,x order
    if warp:
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
        y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False)
    for ax in (2, 3, 4):
        if torch.rand(1).item() < 0.5:
            x, y = x.flip(ax), y.flip(ax)
    s = (n, x.shape[1], 1, 1, 1)

    def gate(p):
        """Switch an effect on for a random share of the batch."""
        return (torch.rand(n, 1, 1, 1, 1, device=dev) < p).float()

    x = x * (1 + gate(0.3) * (torch.rand(s, device=dev) - 0.5) * 0.5)
    x = x + gate(0.3) * (torch.rand(s, device=dev) - 0.5) * 0.4
    x = x + gate(0.15) * torch.randn_like(x) * 0.1
    return x, y
