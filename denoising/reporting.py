"""Tables for the console, Markdown and CSV output."""
import csv
import os
import textwrap

METRIC_COLUMNS = ["psnr", "mse", "ssim", "params", "ms", "lin", "shift",
                  "energy", "l1", "dc", "r3db"]


def text_table(title, headers, rows, note=None):
    """Render a bordered plain-text table."""
    rows = [[str(c) for c in r] for r in rows]
    widths = [max(len(c) for c in col) for col in zip(headers, *rows)]
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"

    def line(cells, header=False):
        parts = []
        for i, (cell, w) in enumerate(zip(cells, widths)):
            if header:
                parts.append(cell.center(w))
            else:
                parts.append(cell.ljust(w) if i == 0 else cell.rjust(w))
        return "| " + " | ".join(parts) + " |"

    out = [title, rule, line(headers, header=True), rule]
    out += [line(r) for r in rows]
    out.append(rule)
    if note:
        out.append(textwrap.fill(note, width=len(rule)))
    return "\n".join(out)


def markdown_table(title, headers, rows, note=None):
    """Render a GitHub-flavoured Markdown table."""
    align = "|".join([":--"] + ["--:"] * (len(headers) - 1))
    out = [f"**{title}**", "", "| " + " | ".join(headers) + " |", f"|{align}|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    if note:
        out += ["", f"*{note}*"]
    return "\n".join(out)


def build_tables(results, training, sweep_sigmas, sweep, n_test, sigma, device):
    """Return the result tables as dicts with title, headers, rows and note."""
    base = results["Noisy Input"]["psnr"]

    performance = [
        [n, f"{r['psnr']:.2f}", f"{r['psnr'] - base:+.2f}", f"{r['mse']:.4f}",
         f"{r['ssim']:.4f}", f"{r['params']:,d}", f"{r['ms']:.1f}"]
        for n, r in results.items()]

    properties = [
        [n, f"{r['lin']:.1e}", f"{r['shift']:.1e}", f"{r['l1']:.2f}",
         f"{r['dc']:.3f}", str(r["r3db"]), f"{r['energy']:.3f}"]
        for n, r in results.items()]

    cost = []
    for n in results:
        if n in training:
            t = training[n]
            cost.append([n, f"{results[n]['params']:,d}", f"{t['iterations']:,d}",
                         f"{t['seconds']:.1f}", f"{1000 * t['seconds'] / t['iterations']:.1f}"])
        elif n != "Noisy Input":
            cost.append([n, f"{results[n]['params']:,d}", "-", "-", "-"])

    noise = [[f"{s:.1f}"] + [f"{sweep[n][i]:.2f}" for n in sweep]
             for i, s in enumerate(sweep_sigmas)]

    return [
        dict(title=f"Table 1. Denoising performance ({n_test:,} test images, sigma = {sigma})",
             headers=["System", "PSNR (dB)", "Gain (dB)", "MSE", "SSIM", "Params", "Latency (ms)"],
             rows=performance,
             note=f"Latency: time to filter the full test set on {device}."),
        dict(title="Table 2. Verification of linear time-invariant properties",
             headers=["System", "Linearity err.", "Shift err.", "L1 norm of h",
                      "DC gain", "-3 dB radius", "Energy gain"],
             rows=properties,
             note=("Errors are relative residuals (0 = ideal). The L1 norm of the impulse response "
                   "bounds BIBO stability. -3 dB radius is in DFT bins, relative to the DC gain.")),
        dict(title="Table 3. Training cost",
             headers=["System", "Parameters", "Iterations", "Time (s)", "ms / iteration"],
             rows=cost, note=None),
        dict(title="Table 4. PSNR (dB) at different noise levels",
             headers=["Noise std"] + list(sweep),
             rows=noise,
             note=f"Filters trained at sigma = {sigma}."),
    ]


def print_tables(tables):
    for t in tables:
        print()
        print(text_table(t["title"], t["headers"], t["rows"], t["note"]))


def save_markdown(tables, setup, path):
    blocks = [markdown_table("Experimental setup", ["Parameter", "Value"], setup)]
    blocks += [markdown_table(t["title"], t["headers"], t["rows"], t["note"]) for t in tables]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(blocks) + "\n")


def save_csv(results, sweep_sigmas, sweep, out_dir):
    with open(os.path.join(out_dir, "metrics_summary.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["system"] + METRIC_COLUMNS)
        for name, r in results.items():
            writer.writerow([name] + [r[c] for c in METRIC_COLUMNS])
    with open(os.path.join(out_dir, "noise_sweep.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sigma"] + list(sweep))
        for i, s in enumerate(sweep_sigmas):
            writer.writerow([s] + [sweep[n][i] for n in sweep])
