"""Dice plus cross-entropy loss, applied at several resolutions."""

import torch
import torch.nn.functional as F


def dice_bce(logits, target):
    """Overlap loss plus voxel loss. Overlap ignores the ~99% of voxels that are easy background."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p, dims = torch.sigmoid(logits.float()), (0, 2, 3, 4)
    inter = (p * target).sum(dims)
    dice = (2 * inter + 1e-5) / (p.sum(dims) + target.sum(dims) + 1e-5)
    return bce + 1 - dice.mean()


def deep_loss(outputs, target):
    total, norm = 0.0, 0.0
    for i, o in enumerate(outputs):
        t = target if i == 0 else F.interpolate(target, size=o.shape[2:], mode="nearest-exact")
        total, norm = total + dice_bce(o, t) / 2**i, norm + 1 / 2**i
    return total / norm
