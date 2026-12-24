"""Enhanced FNO surrogate for complex-field pulse propagation.

Input/output: (batch, 2, n_t) real/imaginary channels of the complex field,
plus optional parameter conditioning (peak power, width, chirp, beta2, gamma)
broadcast as extra channels. Architecture follows Zeng et al. (2026):
Fourier layers alternated with CNN residual blocks, Fourier-feature input.
Requires PyTorch (CPU build is sufficient).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SpectralConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, modes: int):
        super().__init__()
        self.modes = modes
        scale = 1.0 / (in_ch * out_ch)
        self.weight = nn.Parameter(
            scale * torch.randn(in_ch, out_ch, modes, dtype=torch.cfloat))

    def forward(self, x):
        x_ft = torch.fft.rfft(x, dim=-1)
        out_ft = torch.zeros(x.shape[0], self.weight.shape[1],
                             x_ft.shape[-1], dtype=torch.cfloat,
                             device=x.device)
        m = min(self.modes, x_ft.shape[-1])
        out_ft[:, :, :m] = torch.einsum(
            "bim,iom->bom", x_ft[:, :, :m], self.weight[:, :, :m])
        return torch.fft.irfft(out_ft, n=x.shape[-1], dim=-1)


class ResidualBlock1d(nn.Module):
    def __init__(self, ch: int, kernel: int = 5):
        super().__init__()
        pad = kernel // 2
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, kernel, padding=pad), nn.GELU(),
            nn.Conv1d(ch, ch, kernel, padding=pad))

    def forward(self, x):
        return x + self.net(x)


class EnhancedFNO(nn.Module):
    def __init__(self, width: int = 32, modes: int = 32, layers: int = 4,
                 n_params: int = 5, fourier_features: int = 8):
        super().__init__()
        self.fourier_features = fourier_features
        in_ch = 2 + n_params + 2 * fourier_features
        self.lift = nn.Conv1d(in_ch, width, 1)
        self.spectral = nn.ModuleList(
            SpectralConv1d(width, width, modes) for _ in range(layers))
        self.local = nn.ModuleList(
            nn.Conv1d(width, width, 1) for _ in range(layers))
        self.residual = nn.ModuleList(
            ResidualBlock1d(width) for _ in range(layers))
        self.project = nn.Sequential(
            nn.Conv1d(width, width, 1), nn.GELU(), nn.Conv1d(width, 2, 1))

    def forward(self, field, params):
        # field: (B, 2, N) real/imag; params: (B, n_params)
        b, _, n = field.shape
        t = torch.linspace(-1, 1, n, device=field.device)
        feats = []
        for k in range(1, self.fourier_features + 1):
            feats.append(torch.sin(k * torch.pi * t))
            feats.append(torch.cos(k * torch.pi * t))
        ff = torch.stack(feats).unsqueeze(0).expand(b, -1, -1)
        cond = params.unsqueeze(-1).expand(-1, -1, n)
        x = torch.cat([field, cond, ff], dim=1)
        x = self.lift(x)
        for spec, loc, res in zip(self.spectral, self.local, self.residual):
            x = torch.nn.functional.gelu(spec(x) + loc(x))
            x = res(x)
        return self.project(x)
