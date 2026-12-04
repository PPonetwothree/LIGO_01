"""Evaluate trained detectors (and the matched-filter baseline) on a fixed test set.

    python -m gwdl.evaluate --runs runs/cnn1d runs/spec2d --matched-filter

Writes to --out (default results/):
  roc.png               ROC curves (all SNRs pooled)
  efficiency_vs_snr.png detection efficiency vs SNR at a fixed false-alarm probability
  examples.png          whitened strain + spectrogram for noise / signal / glitch
  metrics.json          AUC, accuracy, efficiency table
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve

from .data import SimConfig, generate_batch, make_test_set
from .matched_filter import matched_filter_stat, template_bank, whitened_templates
from .models import build_model
from .train import get_device, predict

COLORS = {"cnn1d": "#2a6fdb", "spec2d": "#e07a1f", "matched filter": "#555555"}


def load_run(run_dir: Path, device):
    ck = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
    model = build_model(ck["model"], width=ck["width"]).to(device)
    model.load_state_dict(ck["state_dict"])
    return ck["model"], model, ck["sim_config"]


def threshold_at_fap(noise_scores: np.ndarray, fap: float) -> float:
    return float(np.quantile(noise_scores, 1 - fap))


def plot_examples(cfg: SimConfig, path: Path, seed: int = 7):
    rng = np.random.default_rng(seed)
    x_n, _, _ = generate_batch(1, cfg, rng, labels=[0], p_glitch=0.0)
    x_s, _, m = generate_batch(1, cfg, rng, labels=[1], snrs=[20.0], p_glitch=0.0)
    x_g, _, _ = generate_batch(1, cfg, rng, labels=[0], p_glitch=1.0)
    t = np.arange(cfg.n_seg) / cfg.fs
    fig, ax = plt.subplots(2, 3, figsize=(13, 5.5), sharex=True)
    titles = ["Noise only", f"BBH {m['m1'][0]:.0f}+{m['m2'][0]:.0f} Msun, SNR 20", "Noise + blip glitch"]
    for j, (x, title) in enumerate(zip([x_n, x_s, x_g], titles)):
        ax[0, j].plot(t, x[0], lw=0.5, color="#333")
        ax[0, j].set_title(title)
        ax[0, j].set_ylim(-6, 6)
        ax[1, j].specgram(x[0], NFFT=128, Fs=cfg.fs, noverlap=112, cmap="viridis")
        ax[1, j].set_ylim(20, 500)
        ax[1, j].set_xlabel("time [s]")
    ax[0, 0].set_ylabel("whitened strain")
    ax[1, 0].set_ylabel("frequency [Hz]")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", default=[], help="run directories containing model.pt")
    p.add_argument("--matched-filter", action="store_true", help="also run the template-bank baseline")
    p.add_argument("--test-set", default="data/test_set.npz")
    p.add_argument("--fap", type=float, default=0.01, help="false-alarm probability per 2 s segment")
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(a.device)

    runs = [load_run(Path(r), device) for r in a.runs]
    cfg = SimConfig(**runs[0][2]) if runs else SimConfig()

    ts = Path(a.test_set)
    if ts.exists():
        d = np.load(ts)
        x, y, snr, glitch = d["x"], d["y"], d["snr"], d["glitch_snr"]
    else:
        print("simulating test set ...")
        x, y, meta = make_test_set(cfg)
        snr, glitch = meta["snr"], meta["glitch_snr"]
        ts.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ts, x=x, y=y, snr=snr, glitch_snr=glitch)
    print(f"test set: {int((y == 0).sum())} noise, {int((y == 1).sum())} signal")

    scores = {}
    for name, model, _ in runs:
        scores[name] = predict(model, x, device)
    if a.matched_filter:
        print("running matched filter ...")
        bank = template_bank(cfg)
        scores["matched filter"] = matched_filter_stat(x, whitened_templates(cfg, bank))
        print(f"  {len(bank)} templates")

    snr_grid = np.unique(snr[y == 1])
    noise = y == 0
    metrics = {"fap": a.fap, "snr_grid": snr_grid.tolist(), "models": {}}

    fig, ax = plt.subplots(figsize=(5.5, 5))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        auc = roc_auc_score(y, s)
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc:.3f})", color=COLORS.get(name))
        thr = threshold_at_fap(s[noise], a.fap)
        eff = [float((s[(y == 1) & (snr == r)] > thr).mean()) for r in snr_grid]
        # Glitch robustness: how often do glitchy noise samples trigger?
        g = noise & ~np.isnan(glitch)
        clean = noise & np.isnan(glitch)
        # Same, but with the threshold set on Gaussian-only background
        thr_c = threshold_at_fap(s[clean], a.fap)
        eff_c = [float((s[(y == 1) & (snr == r)] > thr_c).mean()) for r in snr_grid]
        m = {"auc": float(auc), "threshold": thr, "efficiency": eff, "efficiency_gaussian_bg": eff_c,
             "fap_glitch_samples": float((s[g] > thr).mean()) if g.any() else None,
             "fap_clean_samples": float((s[clean] > thr).mean())}
        if name != "matched filter":
            m["accuracy@0.5"] = float(((s > 0.5) == y).mean())
        metrics["models"][name] = m
    ax.plot([0, 1], [0, 1], "k:", lw=0.8)
    ax.set_xscale("log")
    ax.set_xlim(1e-3, 1)
    ax.set_xlabel("false positive rate")
    ax.set_ylabel("true positive rate")
    ax.set_title(f"ROC, test SNR {snr_grid.min():.0f}-{snr_grid.max():.0f}")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "roc.png", dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, key, title in [(axes[0], "efficiency_gaussian_bg", "background: Gaussian noise only"),
                           (axes[1], "efficiency", "background: noise + glitches")]:
        for name, m in metrics["models"].items():
            ax.plot(snr_grid, m[key], "o-", label=name, color=COLORS.get(name))
        ax.set_xlabel("optimal SNR")
        ax.set_title(title)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(f"detection efficiency at FAP = {a.fap:g}")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out / "efficiency_vs_snr.png", dpi=130)
    plt.close(fig)

    plot_examples(cfg, out / "examples.png")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    for key, title in [("efficiency_gaussian_bg", "Gaussian-noise background"), ("efficiency", "noise + glitch background")]:
        print(f"\nefficiency at FAP={a.fap:g}, threshold from {title}")
        print("SNR".ljust(16) + "".join(f"{r:>6.0f}" for r in snr_grid))
        for name, m in metrics["models"].items():
            print(name.ljust(16) + "".join(f"{e:6.2f}" for e in m[key]))
    print("\n" + "model".ljust(16) + "   AUC  glitch FAP")
    for name, m in metrics["models"].items():
        print(name.ljust(16) + f" {m['auc']:.3f}  {m['fap_glitch_samples']:.3f}")
    print(f"\nplots and metrics written to {out}/")


if __name__ == "__main__":
    main()
