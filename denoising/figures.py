"""Figures for the report. All inputs are NumPy arrays or plain Python types."""
import os

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"Spatial FIR": "#d62728", "ILPF (tuned)": "#2ca02c", "Spectral Net": "#1f77b4",
          "Noisy Input": "#7f7f7f", "Clean": "#000000"}


def apply_style():
    plt.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.linestyle": ":", "grid.alpha": 0.5,
        "figure.dpi": 100, "savefig.dpi": 250,
    })


def _save(fig, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, name))


def _smooth(values, window=9):
    return np.convolve(values, np.ones(window) / window, mode="valid")


def denoising_examples(images, out_dir):
    """One test digit per class; `images` maps row label to an array of shape (10, H, W)."""
    fig, axes = plt.subplots(len(images), 10, figsize=(13, 6.8))
    for r, (label, stack) in enumerate(images.items()):
        for c in range(10):
            ax = axes[r, c]
            ax.imshow(stack[c], cmap="gray", vmin=0, vmax=1)
            ax.grid(False)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(str(c), fontsize=10)
            if c == 0:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=10)
    _save(fig, out_dir, "fig1_denoising_examples.png")
    return fig


def system_responses(magnitudes, impulses, out_dir):
    """Magnitude response (top row) and impulse response (bottom row) per system."""
    names = list(magnitudes)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for c, name in enumerate(names):
        ax = axes[0, c]
        im = ax.imshow(magnitudes[name], cmap="viridis", vmin=0,
                       extent=[-np.pi, np.pi, np.pi, -np.pi])
        ax.grid(False)
        ax.set_title(name)
        ax.set_xlabel(r"$\omega_2$ (rad/sample)")
        if c == 0:
            ax.set_ylabel(r"Magnitude response $|H|$" + "\n" + r"$\omega_1$ (rad/sample)")
        plt.colorbar(im, ax=ax, fraction=0.046)

        ax = axes[1, c]
        peak = np.abs(impulses[name]).max()
        im = ax.imshow(impulses[name], cmap="seismic", vmin=-peak, vmax=peak)
        ax.grid(False)
        ax.set_xlabel("n2")
        ax.set_title(rf"$\|h\|_1$ = {np.abs(impulses[name]).sum():.2f}",
                     fontsize=10, fontweight="normal")
        if c == 0:
            ax.set_ylabel("Impulse response h[n1, n2]\nn1")
        plt.colorbar(im, ax=ax, fraction=0.046)
    _save(fig, out_dir, "fig2_system_characterization.png")
    return fig


def spectral_analysis(psd_profiles, response_profiles, out_dir):
    """Radially averaged power spectra (left) and filter gains (right)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, profile in psd_profiles.items():
        axes[0].semilogy(profile, marker="o", ms=3, color=COLORS[name], label=name)
    axes[0].set(title="(a) Radially averaged power spectral density",
                xlabel="Radial frequency (DFT bins)", ylabel="Power")
    axes[0].legend(fontsize=8)
    for name, profile in response_profiles.items():
        axes[1].plot(profile, marker="o", ms=3, color=COLORS[name], label=name)
    axes[1].axhline(0.707, color="gray", ls="--", lw=1, label="-3 dB level")
    axes[1].set(title="(b) Radially averaged magnitude response",
                xlabel="Radial frequency (DFT bins)", ylabel=r"$|H|$")
    axes[1].legend(fontsize=8)
    _save(fig, out_dir, "fig3_spectral_analysis.png")
    return fig


def performance(history, sigmas, sweep, radii, ilpf_psnr, best_radius,
                reference_psnr, sigma_train, out_dir):
    """Training curves, noise-level sweep and ILPF cutoff sweep."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    offset = 4  # centre the smoothed curve on its window
    for name in ("Spectral Net", "Spatial FIR"):
        raw = history[name]
        smooth = _smooth(raw)
        style = "-" if name == "Spectral Net" else "--"
        axes[0].plot(raw, color=COLORS[name], alpha=0.2)
        axes[0].plot(range(offset, offset + len(smooth)), smooth,
                     color=COLORS[name], lw=2, ls=style, label=name)
    axes[0].set_yscale("log")
    axes[0].set(title="(a) Training convergence",
                xlabel="Checkpoint (every 5 batches)", ylabel="MSE loss")
    axes[0].legend()

    for name, values in sweep.items():
        axes[1].plot(sigmas, values, marker="o", ms=4, color=COLORS[name], label=name)
    axes[1].axvline(sigma_train, color="gray", ls=":", lw=1)
    axes[1].set(title="(b) Robustness to noise level",
                xlabel="Noise sigma (dotted = training value)", ylabel="PSNR (dB)")
    axes[1].legend(fontsize=8)

    axes[2].plot(radii, ilpf_psnr, marker="o", ms=4, color=COLORS["ILPF (tuned)"],
                 label="Ideal low-pass")
    for name in ("Spectral Net", "Spatial FIR"):
        axes[2].axhline(reference_psnr[name], color=COLORS[name], ls="--", label=name)
    axes[2].axvline(best_radius, color="gray", ls=":", lw=1)
    axes[2].set(title=f"(c) Classical baseline tuning (best r = {best_radius})",
                xlabel="Cutoff radius (DFT bins)", ylabel="PSNR (dB)")
    axes[2].legend(fontsize=8)
    _save(fig, out_dir, "fig4_performance.png")
    return fig
