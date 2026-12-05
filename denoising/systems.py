"""Two-dimensional linear filters compared in the study.

The spectral and ideal filters act through the FFT, i.e. by circular
convolution. The FIR filter uses zero-padded linear convolution.
"""
import torch
import torch.nn as nn


class SpectralFilter2D(nn.Module):
    """Learnable frequency response applied to the 2-D DFT of the input.

    One complex weight is kept per retained frequency bin of the real FFT;
    bins outside the retained block are set to zero.
    """

    def __init__(self, channels, modes_h, modes_w):
        super().__init__()
        self.modes_h, self.modes_w = modes_h, modes_w
        scale = 1.0 / (channels * channels)
        self.weights = nn.Parameter(
            scale * torch.randn(channels, channels, modes_h, modes_w, dtype=torch.complex64))

    def forward(self, x):
        b, c, h, w = x.shape
        x_ft = torch.fft.rfft2(x)
        out_ft = torch.zeros(b, c, h, w // 2 + 1, dtype=torch.complex64, device=x.device)
        out_ft[:, :, :self.modes_h, :self.modes_w] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[:, :, :self.modes_h, :self.modes_w], self.weights)
        return torch.fft.irfft2(out_ft, s=(h, w))


class IdealLowPassFilter2D(nn.Module):
    """Binary low-pass mask in the frequency domain with a circular cutoff."""

    def __init__(self, height, width, cutoff_radius):
        super().__init__()
        self.height, self.width, self.cutoff_radius = height, width, cutoff_radius
        u = torch.arange(height)
        u_dist = torch.minimum(u, height - u).float()  # wrap-around distance
        v = torch.arange(width // 2 + 1).float()
        dist = torch.sqrt(u_dist[:, None] ** 2 + v[None, :] ** 2)
        self.register_buffer("mask", (dist <= cutoff_radius).float())

    def forward(self, x):
        return torch.fft.irfft2(torch.fft.rfft2(x) * self.mask, s=(self.height, self.width))


class SpatialFIRFilter2D(nn.Module):
    """Learnable 2-D FIR filter. The bias is omitted so the map stays linear."""

    def __init__(self, channels, kernel_size):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, kernel_size,
                              padding=kernel_size // 2, bias=False)

    def forward(self, x):
        return self.conv(x)
