"""Slide a trained detector over a long strain stream.

Real LIGO data around a catalogued event (needs `pip install gwpy gwosc` and
internet access to gwosc.org):
    python -m gwdl.scan --run runs/cnn1d --event GW150914 --detector H1

Synthetic stream with a known injection (no internet needed):
    python -m gwdl.scan --run runs/cnn1d --synthetic --snr 12

The PSD is estimated from the data itself with Welch's method (median average),
the stream is whitened and band-passed exactly like the training data, then cut
into overlapping 2 s windows that are scored by the network.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from . import physics
from .data import SimConfig, _place, welch_psd, whiten
from .evaluate import load_run
from .train import get_device, predict


def fetch_gwosc(event: str, detector: str, fs: float, half_width: float = 32.0):
    from gwosc.datasets import event_gps
    from gwpy.timeseries import TimeSeries
    from scipy.signal import resample_poly

    t0 = event_gps(event)
    ts = TimeSeries.fetch_open_data(detector, t0 - half_width, t0 + half_width, sample_rate=4096, cache=True)
    x = np.asarray(ts.value, float)
    x = resample_poly(x, int(fs), 4096)
    return x, t0 - half_width, t0


def synthetic_stream(cfg: SimConfig, dur: float, snr: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    n = int(dur * cfg.fs)
    x = physics.colored_noise(n, cfg.fs, rng=rng)
    h, peak = physics.waveform(36.0, 29.0, cfg.fs, cfg.f_low, 0.3, cfg.approximant)  # GW150914-like masses
    t_event = dur / 2
    inj = np.zeros(n)
    _place(inj, h, peak, int(t_event * cfg.fs))
    win = np.zeros(n)
    seg = slice(int((t_event - 1.5) * cfg.fs), int((t_event + 0.5) * cfg.fs))
    win[seg] = inj[seg]
    x += inj * snr / physics.optimal_snr(win, cfg.fs)
    return x, 0.0, t_event


def scan(model, device, x: np.ndarray, cfg: SimConfig, step: float = 0.125):
    from scipy.signal import butter, sosfiltfilt

    # High-pass first: the enormous sub-20 Hz (seismic) power otherwise leaks
    # through the Welch window and ruins the PSD estimate in the science band.
    x = sosfiltfilt(butter(8, 0.75 * cfg.f_low, "highpass", fs=cfg.fs, output="sos"), x)
    psd = welch_psd(x, cfg.fs, len(x))
    w = whiten(x, cfg.fs, psd, cfg.f_low, cfg.f_high, alpha=0.1)
    n_seg, hop = cfg.n_seg, int(step * cfg.fs)
    edge = int(2 * cfg.fs)  # skip filter edge effects
    starts = np.arange(edge, len(w) - n_seg - edge, hop)
    windows = np.stack([w[s:s + n_seg] for s in starts]).astype(np.float32)
    scores = predict(model, windows, device)
    centers = (starts + n_seg / 2) / cfg.fs
    return w, centers, scores


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--event", default="GW150914")
    p.add_argument("--detector", default="H1")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--snr", type=float, default=12.0, help="injection SNR for --synthetic")
    p.add_argument("--out", default="results")
    p.add_argument("--device", default="auto")
    a = p.parse_args(argv)

    device = get_device(a.device)
    name, model, sim = load_run(Path(a.run), device)
    cfg = SimConfig(**sim)

    if a.synthetic:
        x, t_start, t_event = synthetic_stream(cfg, 64.0, a.snr)
        label = f"synthetic 36+29 Msun injection, SNR {a.snr:g}"
    else:
        x, t_start, t_event = fetch_gwosc(a.event, a.detector, cfg.fs)
        label = f"{a.event} {a.detector}"
    w, centers, scores = scan(model, device, x, cfg)
    t_rel_event = t_event - t_start

    i = int(np.argmax(scores))
    print(f"{label}: max score {scores[i]:.3f} at t = {centers[i] - t_rel_event:+.2f} s from event; "
          f"median score {np.median(scores):.3f}")

    t = np.arange(len(w)) / cfg.fs - t_rel_event
    t_peak = centers[i] - t_rel_event
    fig, ax = plt.subplots(3, 1, figsize=(10, 8))
    ax[0].plot(t, w, lw=0.3, color="#333")
    ax[0].set_ylabel("whitened strain")
    ax[0].set_ylim(-8, 8)
    ax[0].set_title(label)
    # Zoomed spectrogram around the highest-scoring window
    z = (t > t_peak - 1.5) & (t < t_peak + 1.5)
    ax[1].specgram(w[z], NFFT=128, Fs=cfg.fs, noverlap=120, cmap="viridis",
                   xextent=(t[z][0], t[z][-1]))
    ax[1].set_ylim(20, 500)
    ax[1].set_ylabel("frequency [Hz]")
    ax[1].set_title("zoom on highest-scoring window", fontsize=10)
    ax[2].plot(centers - t_rel_event, scores, color="#2a6fdb")
    ax[2].axvline(0, color="r", ls=":", lw=1, label="true event time")
    ax[2].set_ylabel(f"{name} score")
    ax[2].set_xlabel("time from event [s]  (score plotted at window centre)")
    ax[2].set_ylim(-0.02, 1.02)
    ax[2].legend(loc="upper right")
    for k in (0, 2):
        ax[k].set_xlim(centers[0] - t_rel_event - 1, centers[-1] - t_rel_event + 1)
    fig.tight_layout()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fname = out / f"scan_{'synthetic' if a.synthetic else a.event + '_' + a.detector}_{name}.png"
    fig.savefig(fname, dpi=130)
    print(f"plot written to {fname}")


if __name__ == "__main__":
    main()
