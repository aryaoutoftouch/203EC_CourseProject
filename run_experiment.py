"""Learnable Spectral Transfer Functions for Image Denoising:
A Frequency-Domain LTI Systems Perspective vs. Spatial FIR and Ideal Low-Pass Filtering.

Trains the spectral and spatial FIR filters on noisy MNIST digits, tunes the ideal
low-pass baseline, and reports image-quality metrics together with checks of
linearity, shift invariance, stability and frequency-domain behaviour.

Usage: python run_experiment.py [--epochs N] [--train-limit N] [--show]
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from denoising import figures, reporting
from denoising.metrics import (add_noise, apply_batched, count_parameters, frequency_response,
                               half_power_radius, impulse_response, inference_time_ms,
                               lti_diagnostics, per_image_psnr, radial_profile, radial_psd, ssim)
from denoising.systems import IdealLowPassFilter2D, SpatialFIRFilter2D, SpectralFilter2D
from denoising.training import train

IMAGE_SIZE = (28, 28)
FIR_KERNEL = 15
CUTOFF_RADII = range(2, 21)
SWEEP_SIGMAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8]
TEST_NOISE_SEED = 123
SWEEP_NOISE_SEED = 7
PSD_IMAGES = 2000


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--epochs", type=int, default=1, help="training epochs (default: 1)")
    p.add_argument("--sigma", type=float, default=0.4, help="training/test noise std (default: 0.4)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default: 0)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=5e-3)
    p.add_argument("--train-limit", type=int, default=None,
                   help="use only the first N training images (faster on CPU)")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--show", action="store_true", help="display figures after saving")
    return p.parse_args()


def to_numpy(batch, indices):
    return batch[indices, 0].cpu().numpy()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    height, width = IMAGE_SIZE

    # Data
    to_tensor = transforms.ToTensor()
    train_set = datasets.MNIST(args.data_dir, train=True, download=True, transform=to_tensor)
    test_set = datasets.MNIST(args.data_dir, train=False, download=True, transform=to_tensor)
    if args.train_limit:
        train_set = Subset(train_set, range(args.train_limit))
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True)

    clean_cpu = test_set.data.float().div(255).unsqueeze(1)
    clean = clean_cpu.to(device)
    labels = test_set.targets.to(device)
    noisy = add_noise(clean_cpu, args.sigma, TEST_NOISE_SEED, device)

    # Systems and training
    torch.manual_seed(args.seed)
    spectral = SpectralFilter2D(1, modes_h=height, modes_w=width // 2 + 1).to(device)
    torch.manual_seed(args.seed)
    spatial = SpatialFIRFilter2D(1, FIR_KERNEL).to(device)

    print(f"Training on {len(train_set):,} images for {args.epochs} epoch(s) on {device}")
    hist_spectral, t_spectral = train(spectral, loader, device, args.sigma,
                                      args.epochs, args.lr, args.seed)
    hist_spatial, t_spatial = train(spatial, loader, device, args.sigma,
                                    args.epochs, args.lr, args.seed)
    iterations = len(loader) * args.epochs

    # Ideal low-pass baseline: cutoff chosen by sweep on the evaluation set
    radii = list(CUTOFF_RADII)
    ilpf_psnr = [per_image_psnr(clean, apply_batched(
        IdealLowPassFilter2D(height, width, r).to(device), noisy)).mean().item() for r in radii]
    best_radius = radii[int(np.argmax(ilpf_psnr))]
    ilpf = IdealLowPassFilter2D(height, width, best_radius).to(device)

    systems = {"Noisy Input": nn.Identity(), "Spatial FIR": spatial,
               "ILPF (tuned)": ilpf, "Spectral Net": spectral}

    # Evaluation
    results, outputs = {}, {}
    for name, system in systems.items():
        out = apply_batched(system, noisy)
        outputs[name] = out
        linearity, shift_error, energy = lti_diagnostics(system, noisy)
        h = impulse_response(system, IMAGE_SIZE, device)
        response = frequency_response(h)
        results[name] = dict(
            psnr=per_image_psnr(clean, out).mean().item(),
            mse=((clean - out) ** 2).mean().item(),
            ssim=ssim(clean, out),
            params=count_parameters(system),
            ms=inference_time_ms(system, noisy),
            lin=linearity, shift=shift_error, energy=energy,
            l1=h.abs().sum().item(),
            dc=response[height // 2, width // 2].abs().item(),
            r3db=half_power_radius(radial_profile(response.abs().numpy())))

    sweep = {name: [] for name in systems}
    for sigma in SWEEP_SIGMAS:
        noisy_sweep = add_noise(clean_cpu, sigma, SWEEP_NOISE_SEED, device)
        for name, system in systems.items():
            sweep[name].append(
                per_image_psnr(clean, apply_batched(system, noisy_sweep)).mean().item())

    # Tables
    training = {"Spectral Net": dict(iterations=iterations, seconds=t_spectral),
                "Spatial FIR": dict(iterations=iterations, seconds=t_spatial)}
    setup = [["Dataset", "MNIST, 28 x 28"],
             ["Train / test images", f"{len(train_set):,} / {len(clean):,}"],
             ["Noise", f"additive Gaussian, sigma = {args.sigma}"],
             ["Optimiser", f"AdamW, lr = {args.lr}, batch size {args.batch_size}"],
             ["Epochs / iterations", f"{args.epochs} / {iterations:,}"],
             ["FIR kernel", f"{FIR_KERNEL} x {FIR_KERNEL}"],
             ["ILPF cutoff radius", f"{best_radius} (selected on the test set)"],
             ["Seed", str(args.seed)],
             ["Device", str(device)]]
    tables = reporting.build_tables(results, training, SWEEP_SIGMAS, sweep,
                                    len(clean), args.sigma, device)
    print()
    print(reporting.text_table("Experimental setup", ["Parameter", "Value"], setup))
    reporting.print_tables(tables)
    reporting.save_markdown(tables, setup, os.path.join(args.out, "tables.md"))
    reporting.save_csv(results, SWEEP_SIGMAS, sweep, args.out)

    # Figures
    figures.apply_style()
    digits = [(labels == d).nonzero()[0].item() for d in range(10)]
    selected = ["Spatial FIR", "ILPF (tuned)", "Spectral Net"]
    impulses = {n: impulse_response(systems[n], IMAGE_SIZE, device) for n in selected}
    responses = {n: frequency_response(impulses[n]) for n in selected}

    gallery = {"Clean": to_numpy(clean, digits), "Noisy": to_numpy(noisy, digits)}
    gallery.update({n: to_numpy(outputs[n], digits) for n in selected})
    psd_inputs = {"Clean": clean, "Noisy Input": noisy}
    psd_inputs.update({n: outputs[n] for n in selected})

    figures.denoising_examples(gallery, args.out)
    figures.system_responses({n: responses[n].abs().numpy() for n in selected},
                             {n: impulses[n].numpy() for n in selected}, args.out)
    figures.spectral_analysis(
        {n: radial_psd(x[:PSD_IMAGES]) for n, x in psd_inputs.items()},
        {n: radial_profile(responses[n].abs().numpy()) for n in selected}, args.out)
    figures.performance(
        {"Spectral Net": hist_spectral, "Spatial FIR": hist_spatial},
        SWEEP_SIGMAS, sweep, radii, ilpf_psnr, best_radius,
        {n: results[n]["psnr"] for n in ("Spectral Net", "Spatial FIR")},
        args.sigma, args.out)

    print(f"\nTables, metrics and figures written to {args.out}/")
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
