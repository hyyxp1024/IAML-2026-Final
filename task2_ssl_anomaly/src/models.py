"""Models for Task 2: ResNet-18 (96x96) backbone, Conv-AE/VAE, SimCLR, SimSiam, MAE & DINO."""

from __future__ import annotations

from typing import Any

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18


def build_resnet18_encoder() -> tuple[nn.Module, int]:
    """Build a 96x96 STL-10-friendly ResNet-18 encoder outputting 512-d pooled features.

    Uses a 3x3 stride-2 stem without MaxPool so 96x96 inputs progress through
    48 -> 24 -> 12 -> 6 feature maps (matching standard 224x224 ResNet-18 spatial
    scale 56 -> 28 -> 14 -> 7 while keeping exact ResNet-18 residual stages and ~4x
    higher throughput than CIFAR's stride-1 stem).
    """
    m = resnet18(weights=None)
    m.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
    m.maxpool = nn.Identity()
    m.fc = nn.Identity()
    return m, 512


class ConvDecoder96(nn.Module):
    """Symmetric upsampling decoder mapping a latent vector back to (3, 96, 96) in [0, 1]."""

    def __init__(self, latent_dim: int = 128) -> None:
        super().__init__()
        self.fc = nn.Linear(latent_dim, 512 * 6 * 6)
        self.deconv = nn.Sequential(
            # 6 -> 12
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            # 12 -> 24
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # 24 -> 48
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # 48 -> 96
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc(z).view(-1, 512, 6, 6)
        return self.deconv(h)


class ConvVAE(nn.Module):
    """ResNet-18 Convolutional Variational Autoencoder (or deterministic AE when variational=False)."""

    def __init__(self, latent_dim: int = 128, variational: bool = True) -> None:
        super().__init__()
        self.encoder, self.feat_dim = build_resnet18_encoder()
        self.latent_dim = latent_dim
        self.variational = variational
        self.fc_mu = nn.Linear(self.feat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.feat_dim, latent_dim) if variational else None
        self.decoder = ConvDecoder96(latent_dim=latent_dim)

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return 512-d backbone representation for downstream probing/k-NN."""
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        h = self.encoder(x)
        mu = self.fc_mu(h)
        if self.variational and self.fc_logvar is not None:
            logvar = self.fc_logvar(h).clamp(-10.0, 10.0)
            if self.training:
                std = torch.exp(0.5 * logvar)
                z = mu + torch.randn_like(std) * std
            else:
                z = mu
            recon = self.decoder(z)
            return recon, mu, logvar
        recon = self.decoder(mu)
        return recon, mu, None

    @staticmethod
    def compute_loss(
        x: torch.Tensor,
        recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor | None,
        kl_weight: float = 1e-3,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (total_loss, recon_mse_mean, kl_mean) in strict FP32 (autocast disabled)."""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            recon_f = recon.float()
            x_f = x.float()
            recon_mse = F.mse_loss(recon_f, x_f, reduction="mean")
            if logvar is None:
                zero = torch.zeros_like(recon_mse)
                return recon_mse, recon_mse, zero
            mu_f = mu.float()
            logvar_f = logvar.float()
            # Mean KL per latent dimension across batch for scale stability with mean MSE
            kl_per_sample = -0.5 * torch.mean(1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp(), dim=1)
            kl = kl_per_sample.mean()
            return recon_mse + kl_weight * kl, recon_mse, kl


class SimCLRModel(nn.Module):
    """SimCLR with shared ResNet-18 encoder and 2-layer MLP projection head."""

    def __init__(self, proj_dim: int = 128, proj_hidden_dim: int = 512) -> None:
        super().__init__()
        self.encoder, self.feat_dim = build_resnet18_encoder()
        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, proj_hidden_dim, bias=False),
            nn.BatchNorm1d(proj_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_hidden_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim, affine=False),
        )

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z1 = self.projector(self.encoder(x1))
        z2 = self.projector(self.encoder(x2))
        return z1, z2


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Symmetric NT-Xent (InfoNCE) loss for SimCLR (computed strictly in FP32 to avoid FP16 matmul/mask overflow)."""
    with torch.amp.autocast(device_type=z1.device.type, enabled=False):
        bsz = z1.size(0)
        z1_f = F.normalize(z1.float(), dim=1)
        z2_f = F.normalize(z2.float(), dim=1)
        z = torch.cat([z1_f, z2_f], dim=0)  # (2B, D)

        sim = torch.matmul(z, z.t()) / float(temperature)  # (2B, 2B) in FP32
        mask = torch.eye(2 * bsz, device=z.device, dtype=torch.bool)
        sim = sim.masked_fill(mask, -1e9)

        labels = torch.cat(
            [torch.arange(bsz, 2 * bsz, device=z.device), torch.arange(0, bsz, device=z.device)],
            dim=0,
        )
        return F.cross_entropy(sim, labels)


class SimSiamModel(nn.Module):
    """SimSiam (negative-free self-supervised learning with stop-gradient predictor)."""

    def __init__(self, proj_dim: int = 512, pred_dim: int = 128) -> None:
        super().__init__()
        self.encoder, self.feat_dim = build_resnet18_encoder()
        self.projector = nn.Sequential(
            nn.Linear(self.feat_dim, self.feat_dim, bias=False),
            nn.BatchNorm1d(self.feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.feat_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim, affine=False),
        )
        self.predictor = nn.Sequential(
            nn.Linear(proj_dim, pred_dim, bias=False),
            nn.BatchNorm1d(pred_dim),
            nn.ReLU(inplace=True),
            nn.Linear(pred_dim, proj_dim),
        )

    def encode_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        z1 = self.projector(self.encoder(x1))
        z2 = self.projector(self.encoder(x2))
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        return p1, p2, z1.detach(), z2.detach()

    @staticmethod
    def compute_loss(p1: torch.Tensor, p2: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=p1.device.type, enabled=False):
            loss1 = -F.cosine_similarity(p1.float(), z2.float(), dim=-1).mean()
            loss2 = -F.cosine_similarity(p2.float(), z1.float(), dim=-1).mean()
            return 0.5 * (loss1 + loss2)


class SupervisedResNet18(nn.Module):
    """Identical ResNet-18 96x96 backbone with linear classifier for scratch supervised baseline."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.encoder, self.feat_dim = build_resnet18_encoder()
        self.classifier = nn.Linear(self.feat_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.encoder(x))


PRETRAINED_SSL_SPECS: dict[str, dict[str, Any]] = {
    "mae_vit_base": {
        "display_name": "MAE (ViT-Base/16, Pretrained)",
        "timm_name": "vit_base_patch16_224.mae",
        "img_size": 224,
        "normalize": "imagenet",
    },
    "dino_vit_small": {
        "display_name": "DINO (ViT-Small/16, Pretrained)",
        "timm_name": "vit_small_patch16_224.dino",
        "img_size": 224,
        "normalize": "imagenet",
    },
}


def build_pretrained_ssl_encoder(name: str) -> tuple[nn.Module, dict[str, Any]]:
    """Load frozen open-source pretrained MAE or DINO encoder via timm."""
    if name not in PRETRAINED_SSL_SPECS:
        raise ValueError(f"Unknown pretrained SSL encoder: {name!r}")
    spec = dict(PRETRAINED_SSL_SPECS[name])
    model = timm.create_model(spec["timm_name"], pretrained=True, num_classes=0)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    spec["feat_dim"] = int(model.num_features)
    return model, spec
