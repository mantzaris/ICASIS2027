"""Example extension: two conditionally independent Gaussian residuals given the inputs."""
import math
import torch
from torch import nn
from fusion.models import mlp


class PairedGaussian(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.net = mlp(inputs, width, 4)

    def moments(self, context):
        mean, log_scale = self.net(context).chunk(2, dim=-1)
        return mean, log_scale.clamp(-6, 6)

    def log_prob(self, residual, context):
        mean, log_scale = self.moments(context)
        z = (residual - mean) * torch.exp(-log_scale)
        return (-0.5 * (z.square() + math.log(2 * math.pi)) - log_scale).sum(-1)

    def sample_rows(self, context, base):
        mean, log_scale = self.moments(context)
        return mean[:, None, :] + log_scale.exp()[:, None, :] * base


def build(inputs, width):
    return PairedGaussian(inputs, width)
