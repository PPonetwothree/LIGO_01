"""Synthetic dataset: whitened detector strain with/without a BBH chirp.

Pipeline for one sample (mirrors what a real search does):
  1. colored Gaussian noise with the aLIGO PSD over a 4 s buffer
  2. optional BBH injection, rescaled to a target optimal SNR
  3. optional glitch (sine-Gaussian blip) in either class, to make it realistic
  4. Tukey window -> whiten with the PSD -> band-pass 20-500 Hz
  5. crop the central 2 s (edge effects of the filter are thrown away)
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.signal.windows import tukey

from . import physics


@dataclass
class SimConfig:
    fs: float = 2048.0          # sample rate [Hz]
    seg_dur: float = 2.0        # what the network sees [s]
    buf_dur: float = 4.0        # simulation buffer, cropped to seg_dur [s]
    f_low: float = 20.0         # band-pass low edge [Hz]
    f_high: float = 500.0       # band-pass high edge [Hz]
    m_min: float = 10.0         # component masses [Msun]
    m_max: float = 50.0
    snr_min: float = 5.0        # training SNR range (optimal SNR in the 2 s window)
    snr_max: float = 20.0
    merger_min: float = 0.55    # merger time as a fraction of the segment
    merger_max: float = 0.90
    p_glitch: float = 0.25      # probability of a blip glitch in a sample
    glitch_snr: tuple = (6.0, 25.0)
    approximant: str = "toy"    # or e.g. "IMRPhenomD" if PyCBC is installed

    @property
    def n_seg(self) -> int:
        return int(self.seg_dur * self.fs)

    @property
    def n_buf(self) -> int:
        return int(self.buf_dur * self.fs)

    @property
    def crop(self) -> slice:
        start = (self.n_buf - self.n_seg) // 2
        return slice(start, start + self.n_seg)

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------
# Whitening
# --------------------------------------------------------------------------
def whitening_filter(n: int, fs: float, psd: np.ndarray, f_low: float, f_high: float) -> np.ndarray:
    """Frequency-domain filter 1/sqrt(S(f)) with smooth band-pass edges.

    Normalised so that whitened Gaussian noise has unit variance.
    `psd` is sampled on np.fft.rfftfreq(n, 1/fs).
    """
    f = np.fft.rfftfreq(n, 1 / fs)
    band = np.zeros_like(f)
    edge = 5.0  # Hz, cosine roll-off width
    band[(f >= f_low + edge) & (f <= f_high - edge)] = 1.0
    lo = (f >= f_low) & (f < f_low + edge)
    band[lo] = 0.5 - 0.5 * np.cos(np.pi * (f[lo] - f_low) / edge)
    hi = (f > f_high - edge) & (f <= f_high)
    band[hi] = 0.5 + 0.5 * np.cos(np.pi * (f[hi] - (f_high - edge)) / edge)
    filt = band * np.sqrt(2.0 / (fs * psd))
    return filt / np.sqrt(np.mean(band**2))


def whiten(x: np.ndarray, fs: float, psd: np.ndarray, f_low=20.0, f_high=500.0, alpha=0.25) -> np.ndarray:
    """Window, whiten and band-pass time series x (last axis)."""
    n = x.shape[-1]
    win = tukey(n, alpha)
    filt = whitening_filter(n, fs, psd, f_low, f_high)
    return np.fft.irfft(np.fft.rfft(x * win, axis=-1) * filt, n=n, axis=-1)


def welch_psd(x: np.ndarray, fs: float, n_target: int, seg_dur: float = 4.0) -> np.ndarray:
    """Estimate a PSD with Welch's method and interpolate onto rfftfreq(n_target)."""
    from scipy.signal import welch

    f, p = welch(x, fs=fs, nperseg=int(seg_dur * fs), window="hann", average="median")
    ft = np.fft.rfftfreq(n_target, 1 / fs)
    return np.interp(ft, f, p)


# --------------------------------------------------------------------------
# Sample generation
# --------------------------------------------------------------------------
def _place(buf: np.ndarray, h: np.ndarray, peak_idx: int, target_idx: int):
    """Add h into buf so that h[peak_idx] lands at buf[target_idx] (clipping)."""
    start = target_idx - peak_idx
    a, b = max(start, 0), min(start + len(h), len(buf))
    if b > a:
        buf[a:b] += h[a - start:b - start]


def generate_batch(n: int, cfg: SimConfig, rng: np.random.Generator,
                   labels: np.ndarray | None = None, snrs: np.ndarray | None = None,
                   p_glitch: float | None = None):
    """Generate n whitened segments.

    labels: 0/1 per sample (default: balanced random).
    snrs:   target optimal SNR per sample (default: uniform in cfg range).
    Returns x (n, n_seg) float32, y (n,), meta dict of per-sample arrays.
    """
    labels = rng.integers(0, 2, n) if labels is None else np.asarray(labels)
    snrs = rng.uniform(cfg.snr_min, cfg.snr_max, n) if snrs is None else np.asarray(snrs, float)
    p_glitch = cfg.p_glitch if p_glitch is None else p_glitch
    fs, nb, crop = cfg.fs, cfg.n_buf, cfg.crop

    psd = physics.aligo_psd(np.fft.rfftfreq(nb, 1 / fs))
    psd_fn = physics.aligo_psd
    strain = physics.colored_noise(nb, fs, rng=rng, batch=n)

    meta = {k: np.full(n, np.nan) for k in ("snr", "m1", "m2", "t_merger", "glitch_snr")}
    for i in range(n):
        if labels[i] == 1:
            m1, m2 = np.sort(rng.uniform(cfg.m_min, cfg.m_max, 2))[::-1]
            h, peak = physics.waveform(m1, m2, fs, cfg.f_low, rng.uniform(0, 2 * np.pi), cfg.approximant)
            frac = rng.uniform(cfg.merger_min, cfg.merger_max)
            target = crop.start + int(frac * cfg.n_seg)
            inj = np.zeros(nb)
            _place(inj, h, peak, target)
            # SNR measured on the part of the signal inside the analysis window
            vis = np.zeros(nb)
            vis[crop] = inj[crop]
            rho = physics.optimal_snr(vis, fs, psd_fn, cfg.f_low)
            strain[i] += inj * (snrs[i] / rho)
            meta["snr"][i], meta["m1"][i], meta["m2"][i] = snrs[i], m1, m2
            meta["t_merger"][i] = frac * cfg.seg_dur
        if rng.random() < p_glitch:
            g = physics.sine_gaussian(fs, rng.uniform(30, 250), rng.uniform(3, 12), rng.uniform(0, 2 * np.pi))
            gbuf = np.zeros(nb)
            _place(gbuf, g, len(g) // 2, crop.start + rng.integers(0, cfg.n_seg))
            gsnr = rng.uniform(*cfg.glitch_snr)
            strain[i] += gbuf * gsnr / physics.optimal_snr(gbuf, fs, psd_fn, cfg.f_low)
            meta["glitch_snr"][i] = gsnr

    white = whiten(strain, fs, psd, cfg.f_low, cfg.f_high)[:, crop]
    return white.astype(np.float32), labels.astype(np.float32), meta


def make_test_set(cfg: SimConfig, seed: int = 1234, n_noise: int = 3000,
                  n_per_snr: int = 400, snr_grid=(4, 6, 8, 10, 12, 15, 20)):
    """Fixed evaluation set: pure-noise samples + signals on an SNR grid."""
    rng = np.random.default_rng(seed)
    snrs = np.concatenate([np.zeros(n_noise), np.repeat(np.asarray(snr_grid, float), n_per_snr)])
    labels = (snrs > 0).astype(int)
    x, y, meta = generate_batch(len(labels), cfg, rng, labels=labels, snrs=np.where(snrs > 0, snrs, 1.0))
    return x, y, meta
