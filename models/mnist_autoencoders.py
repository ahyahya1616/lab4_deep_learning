"""Convolutional Auto-Encoder and Variational Auto-Encoder architectures for MNIST.

Author: Yahya Ahmane
"""

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_conv_encoder() -> nn.Sequential:
    """Build the shared 2-stage convolutional encoder: (1, 28, 28) -> (64, 7, 7)."""
    return nn.Sequential(
        nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
    )


def _make_conv_decoder() -> nn.Sequential:
    """Build the shared 2-stage transposed-conv decoder: (64, 7, 7) -> (1, 28, 28)."""
    return nn.Sequential(
        nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1, output_padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(32, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
        nn.Sigmoid(),
    )


class ConvAutoEncoder(nn.Module):
    """Deterministic Convolutional Auto-Encoder for 28x28 grayscale images."""

    def __init__(self, latent_dim: int = 2) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder_conv = _make_conv_encoder()
        self.encoder_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, latent_dim),
        )

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 64 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.decoder_conv = _make_conv_decoder()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Project input images into the deterministic latent vector z."""
        return self.encoder_fc(self.encoder_conv(x))

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct images from latent vectors z."""
        features = self.decoder_fc(z).view(-1, 64, 7, 7)
        return self.decoder_conv(features)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.decode(z), z


class ConvVAE(nn.Module):
    """Convolutional Variational Auto-Encoder for 28x28 grayscale images."""

    def __init__(self, latent_dim: int = 2) -> None:
        super().__init__()
        self.latent_dim = latent_dim

        self.encoder_conv = _make_conv_encoder()
        self.encoder_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 256),
            nn.ReLU(inplace=True),
        )
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        self.decoder_fc = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 64 * 7 * 7),
            nn.ReLU(inplace=True),
        )
        self.decoder_conv = _make_conv_decoder()

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return posterior parameters (mu, logvar) for input images."""
        hidden = self.encoder_fc(self.encoder_conv(x))
        return self.fc_mu(hidden), self.fc_logvar(hidden)

    @staticmethod
    def reparameterize(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Sample z ~ N(mu, sigma^2 I) using the reparameterization trick."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstruct images from sampled latent vectors z."""
        features = self.decoder_fc(z).view(-1, 64, 7, 7)
        return self.decoder_conv(features)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


def vae_loss_function(
    x_recon: torch.Tensor,
    x: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-sample ELBO loss: BCE reconstruction + beta * KL divergence.

    Returns:
        Tuple of (total_loss, recon_loss, kl_loss) averaged over the batch.
    """
    batch_size = x.size(0)
    recon_loss = F.binary_cross_entropy(x_recon, x, reduction="sum") / batch_size
    kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp()) / batch_size
    total_loss = recon_loss + beta * kl_loss
    return total_loss, recon_loss, kl_loss
