# Learnable Spectral Transfer Functions for Image Denoising


| Field | Detail |
| :--- | :--- |
| Project Name | Learnable Spectral Transfer Functions for Image Denoising: A Frequency-Domain LTI Systems Perspective vs. Spatial FIR and Ideal Low-Pass Filtering |
| Done By | Arya H. Raval |
| ID Number | 25EC415 |
| Department | Electronics and Communication Engineering |
| Year of Study | 2nd Year (3rd Semester) |
| Subject | 203EC: Signals and Systems |


A frequency-domain LTI systems perspective, compared with spatial FIR and ideal low-pass filtering.

This repository compares three two-dimensional linear filters for removing additive Gaussian noise from MNIST digits: a learnable frequency response (the spectral filter), a learnable 15 x 15 spatial FIR filter, and an ideal low-pass filter (ILPF) with a tuned cutoff. Besides PSNR, MSE and SSIM, the code verifies linearity, shift invariance, BIBO stability, DC gain, cutoff frequency and energy gain from each system's impulse and frequency response. It was written for a Signals and Systems course project.

## Results

Single run on a CPU (seed 0, one epoch, noise standard deviation 0.4, 10,000 test images). The ILPF cutoff was selected on the test set.

**Denoising performance**

| System | PSNR (dB) | Gain (dB) | MSE | SSIM | Params | Latency (ms) |
|:--|--:|--:|--:|--:|--:|--:|
| Noisy Input | 7.96 | +0.00 | 0.1601 | 0.4003 | 0 | 9.5 |
| Spatial FIR | 16.10 | +8.14 | 0.0248 | 0.5511 | 225 | 1727.2 |
| ILPF (tuned, r = 5) | 14.56 | +6.60 | 0.0355 | 0.5081 | 0 | 100.1 |
| Spectral Net | 15.33 | +7.37 | 0.0298 | 0.4964 | 840 | 101.3 |

**Verification of LTI properties**

| System | Linearity err. | Shift err. | L1 norm of h | DC gain | -3 dB radius | Energy gain |
|:--|--:|--:|--:|--:|--:|--:|
| Noisy Input | 0.0e+00 | 0.0e+00 | 1.00 | 1.000 | >14 | 1.000 |
| Spatial FIR | 3.9e-07 | 1.2e-01 | 1.25 | 1.016 | 4 | 0.290 |
| ILPF (tuned, r = 5) | 1.8e-07 | 1.6e-07 | 4.13 | 1.000 | 5 | 0.369 |
| Spectral Net | 2.1e-07 | 1.8e-07 | 3.33 | 0.733 | 5 | 0.245 |

Training took 9.9 s for the spectral filter and 38.6 s for the spatial FIR filter. The spectral filter is faster to train and apply and is exactly shift-invariant, but it is less accurate than the FIR filter, and its loss was still decreasing when training stopped. The figures below show the learned responses.

![Denoising examples](results/fig1_denoising_examples.png)
![System responses](results/fig2_system_characterization.png)
![Spectral analysis](results/fig3_spectral_analysis.png)
![Performance](results/fig4_performance.png)

## Usage

```
pip install -r requirements.txt
python run_experiment.py
```

MNIST is downloaded to `data/` on the first run. The script prints the result tables and writes `tables.md`, `metrics_summary.csv`, `noise_sweep.csv` and four figures to `results/`.

| Option | Default | Description |
|:--|--:|:--|
| `--epochs` | 1 | Training epochs |
| `--sigma` | 0.4 | Noise standard deviation |
| `--seed` | 0 | Random seed |
| `--train-limit` | all | Use only the first N training images |
| `--batch-size` | 128 | Mini-batch size |
| `--lr` | 0.005 | AdamW learning rate |
| `--out` | results | Output directory |
| `--show` | off | Display the figures |

## Layout

```
run_experiment.py        experiment entry point
denoising/
    systems.py           spectral, ideal low-pass and FIR filters
    training.py          training loop
    metrics.py           PSNR, SSIM, LTI diagnostics, frequency analysis
    figures.py           figure generation
    reporting.py         console, Markdown and CSV tables
results/                 figures from the reported run
```

## Notes

Timings depend on hardware and library versions, and noise is random, so values vary slightly between runs. The reported numbers come from a single seed.

## Licence

MIT. See `LICENSE`.
