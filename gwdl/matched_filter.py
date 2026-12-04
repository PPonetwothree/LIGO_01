"""Matched-filter baseline: the classical, (near-)optimal detector for known
signals in Gaussian noise, used by LIGO/Virgo's PyCBC and GstLAL searches.

For whitened data d(t) and a unit-norm whitened template h(t), the SNR time
series is the complex correlation
    z(t0) = <d, h(t - t0)> + i <d, h_90(t - t0)>
and the detection statistic is max over templates and t0 of |z|.

Here: a small template bank on a grid of component masses, computed with FFTs.
Note: there is no chi^2 signal-consistency veto, so loud glitches can fool it.
That is exactly the weakness real pipelines patch with vetoes, and a place where
learned detectors can help.
"""
from __future__ import annotations

import numpy as np

from . import physics
from .data import SimConfig, _place, whitening_filter


def template_bank(cfg: SimConfig, step: float = 4.0):
    masses = np.arange(cfg.m_min, cfg.m_max + 1e-9, step)
    return [(m1, m2) for m1 in masses for m2 in masses if m2 <= m1]


def whitened_templates(cfg: SimConfig, bank) -> np.ndarray:
    """One-sided spectra (K, n_seg//2+1) of unit-norm whitened templates."""
    fs, n = cfg.fs, cfg.n_seg
    psd = physics.aligo_psd(np.fft.rfftfreq(n, 1 / fs))
    filt = whitening_filter(n, fs, psd, cfg.f_low, cfg.f_high)
    out = []
    for m1, m2 in bank:
        h, peak = physics.waveform(m1, m2, fs, cfg.f_low, 0.0, cfg.approximant)
        buf = np.zeros(n)
        _place(buf, h, peak, n - n // 8)  # merger near the end, inspiral fills the window
        tf = np.fft.rfft(buf) * filt
        t = np.fft.irfft(tf, n=n)
        out.append(tf / np.linalg.norm(t))
    return np.array(out)


def matched_filter_stat(x: np.ndarray, tmpl_f: np.ndarray, batch: int = 256) -> np.ndarray:
    """max_{template, lag} |z| for each whitened segment in x (B, n)."""
    n = x.shape[-1]
    stats = np.zeros(len(x))
    for s in range(0, len(x), batch):
        xf = np.fft.rfft(x[s:s + batch], axis=-1)  # (b, F)
        best = np.zeros(len(xf))
        for tf in tmpl_f:
            prod = np.zeros((len(xf), n), complex)
            prod[:, : n // 2 + 1] = xf * np.conj(tf)
            prod[:, 1: n // 2] *= 2.0  # analytic signal -> |z| covers both phases
            z = np.abs(np.fft.ifft(prod, axis=-1))
            best = np.maximum(best, z.max(-1))
        stats[s:s + batch] = best
    return stats
