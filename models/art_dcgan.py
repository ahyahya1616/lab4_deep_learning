"""DCGAN Generator, Discriminator, and weight initialization for 64x64 RGB images.

Author: Yahya Ahmane
"""

import torch
import torch.nn as nn


def weights_init(module: nn.Module) -> None:
    """Initialize Conv layers with N(0, 0.02) and BatchNorm with N(1, 0.02)."""
    layer_name = module.__class__.__name__
    if "Conv" in layer_name:
        nn.init.normal_(module.weight.data, mean=0.0, std=0.02)
    elif "BatchNorm" in layer_name:
        nn.init.normal_(module.weight.data, mean=1.0, std=0.02)
        nn.init.constant_(module.bias.data, 0.0)


def _deconv_block(
    in_channels: int,
    out_channels: int,
    stride: int = 2,
    padding: int = 1,
) -> list:
    """Return a ConvTranspose2d -> BatchNorm2d -> ReLU block."""
    return [
        nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=4, stride=stride, padding=padding, bias=False
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    ]


def _conv_block(
    in_channels: int,
    out_channels: int,
    use_bn: bool = True,
) -> list:
    """Return a Conv2d -> [BatchNorm2d] -> LeakyReLU(0.2) downsampling block."""
    layers = [
        nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False)
    ]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_channels))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class Generator(nn.Module):
    """DCGAN Generator mapping latent noise (nz, 1, 1) to RGB images (nc, 64, 64)."""

    def __init__(self, nz: int = 100, ngf: int = 64, nc: int = 3) -> None:
        super().__init__()
        layers = [
            *_deconv_block(nz, ngf * 8, stride=1, padding=0),
            *_deconv_block(ngf * 8, ngf * 4),
            *_deconv_block(ngf * 4, ngf * 2),
            *_deconv_block(ngf * 2, ngf),
            nn.ConvTranspose2d(ngf, nc, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        ]
        self.main = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.main(z)


class Discriminator(nn.Module):
    """DCGAN Discriminator mapping RGB images (nc, 64, 64) to scalar real/fake logits."""

    def __init__(self, nc: int = 3, ndf: int = 64) -> None:
        super().__init__()
        layers = [
            *_conv_block(nc, ndf, use_bn=False),
            *_conv_block(ndf, ndf * 2, use_bn=True),
            *_conv_block(ndf * 2, ndf * 4, use_bn=True),
            *_conv_block(ndf * 4, ndf * 8, use_bn=True),
            nn.Conv2d(ndf * 8, 1, kernel_size=4, stride=1, padding=0, bias=False),
        ]
        self.main = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.main(x).view(-1)
