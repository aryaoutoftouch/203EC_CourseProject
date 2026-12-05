"""Image-quality metrics and system-theoretic diagnostics."""
import time

import numpy as np
import torch
import torch.nn.functional as F

RADIAL_BINS = 15


@torch.no_grad()
def apply_batched(system, x, batch_size=1000):
    """Apply a system to a large tensor in batches."""
    return torch.cat([system(x[i:i + batch_size]) for i in range(0, len(x), batch_size)])


def add_noise(clean, sigma, seed, device):
    """Add i.i.d. Gaussian noise drawn from a fixed seed."""
    generator = torch.Generator().manual_seed(seed)
    return (clean + sigma * torch.randn(clean.shape, generator=generator)).to(device)


def per_image_psnr(target, output):
    """PSNR in dB for each image, with peak value 1."""
    mse = ((target - output) ** 2).mean(dim=(1, 2, 3))
    return 10 * torch.log10(1.0 / (mse + 1e-10))


def ssim(x, y, window=7):
    """Mean SSIM with a uniform sliding window."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mx, my = F.avg_pool2d(x, window, 1), F.avg_pool2d(y, window, 1)
    vx = F.avg_pool2d(x * x, window, 1) - mx ** 2
    vy = F.avg_pool2d(y * y, window, 1) - my ** 2
    cov = F.avg_pool2d(x * y, window, 1) - mx * my
    s = ((2 * mx * my + c1) * (2 * cov + c2)) / ((mx ** 2 + my ** 2 + c1) * (vx + vy + c2))
    return s.mean().item()


def count_parameters(model):
    """Number of real-valued parameters (a complex weight counts as two)."""
    return sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def inference_time_ms(system, x, repeats=3):
    """Mean time in ms to filter all of x, after one warm-up batch."""
    apply_batched(system, x[:1000])
    synchronize(x.device)
    start = time.time()
    for _ in range(repeats):
        apply_batched(system, x)
    synchronize(x.device)
    return (time.time() - start) / repeats * 1000


def impulse_response(system, size, device):
    """Output of the system for a unit impulse at the image centre."""
    delta = torch.zeros(1, 1, *size, device=device)
    delta[0, 0, size[0] // 2, size[1] // 2] = 1.0
    with torch.no_grad():
        return system(delta)[0, 0].cpu()


def frequency_response(h):
    """Centred 2-D frequency response of a centred impulse response."""
    return torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(h)))


def radial_profile(a):
    """Average of a centred 2-D array over integer radial bins."""
    a = np.asarray(a)
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    y, x = np.indices(a.shape)
    r = np.hypot(y - cy, x - cx).astype(int)
    return (np.bincount(r.ravel(), a.ravel()) / np.bincount(r.ravel()))[:RADIAL_BINS]


def radial_psd(x):
    """Radially averaged power spectral density of a batch of images (N, 1, H, W)."""
    spectrum = torch.fft.fftshift(torch.fft.fft2(x[:, 0]), dim=(-2, -1))
    psd = (spectrum.abs() ** 2 / (x.shape[-2] * x.shape[-1])).mean(0)
    return radial_profile(psd.cpu().numpy())


def half_power_radius(profile):
    """First radial bin where the gain drops below 0.707 of its DC value."""
    below = np.where(profile < 0.707 * profile[0])[0]
    return int(below[0]) if len(below) else f">{RADIAL_BINS - 1}"


@torch.no_grad()
def lti_diagnostics(system, x, a=0.7, b=-1.3, shift=(3, 5)):
    """Relative superposition error, circular shift-invariance error, energy gain."""
    x1, x2 = x[:64], x[64:128]
    combined = system(a * x1 + b * x2)
    separate = a * system(x1) + b * system(x2)
    linearity = ((combined - separate).norm() / (separate.norm() + 1e-12)).item()

    shifted_output = torch.roll(system(x1), shifts=shift, dims=(2, 3))
    output_of_shifted = system(torch.roll(x1, shifts=shift, dims=(2, 3)))
    shift_error = ((shifted_output - output_of_shifted).norm()
                   / (shifted_output.norm() + 1e-12)).item()

    energy_gain = (system(x1).pow(2).sum() / x1.pow(2).sum()).item()
    return linearity, shift_error, energy_gain
