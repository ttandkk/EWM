"""Bipolar differences of adjacent 30 Hz Piper RGB frames."""
import torch


def luma_milli(rgb):
    """BT.601 luma in thousandths of a uint8 level. Keep all intermediates exact."""
    if rgb.dtype != torch.uint8 or rgb.shape[-3] != 3:
        raise ValueError("RGB-Diff expects uint8 RGB with channel axis -3")
    red, green, blue = rgb.unbind(-3)
    return red.float().mul_(299).add_(green, alpha=587).add_(blue, alpha=114)


def adjacent_delta(current, future):
    # The first pair is (k, k+1). Never read history before the policy anchor.
    y = luma_milli(future)
    previous = torch.cat((luma_milli(current).unsqueeze(1), y[:, :-1]), dim=1)
    return y.sub_(previous)


def bipolar_difference(current, future, clip):
    delta = adjacent_delta(current, future).div_(1000.0 * clip).clamp_(-1, 1)
    return torch.stack(((-delta).relu_(), delta.relu_()), dim=-3)
