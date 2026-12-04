"""Physics building blocks: detector noise, compact-binary chirps, glitches, SNR.

Everything here is plain NumPy so it runs anywhere. The waveform is a
phenomenological toy (Newtonian inspiral + smooth merger + quasi-normal-mode
ringdown). It has the right qualitative morphology (a "chirp" whose frequency
and amplitude sweep up, then ring down) and the right mass scaling, but it is
NOT a precision waveform. If PyCBC is installed you can switch to a real
approximant (IMRPhenomD, SEOBNRv4, ...) with `approximant="IMRPhenomD"`.
"""
from __future__ import annotations

import numpy as np

# Physical constants (SI)
G = 6.67430e-11
C = 2.99792458e8
MSUN = 1.98847e30
T_SUN = G * MSUN / C**3  # solar mass in seconds, ~4.925e-6 s


# --------------------------------------------------------------------------
# Detector noise
# --------------------------------------------------------------------------
def aligo_psd(f: np.ndarray, f_low: float = 10.0) -> np.ndarray:
    """One-sided PSD [1/Hz] of Advanced LIGO at design sensitivity.

    Analytic fit from Ajith (2011), arXiv:1107.1267, eq. (4.7):
        S(f) = 1e-49 [x^-4.14 - 5 x^-2 + 111 (1 - x^2 + x^4/2) / (1 + x^2/2)],
        x = f / 215 Hz.
    Below `f_low` the PSD is set to a huge value (seismic wall).
    """
    f = np.asarray(f, dtype=float)
    x = np.maximum(f, 1e-3) / 215.0
    s = 1e-49 * (x**-4.14 - 5 * x**-2 + 111 * (1 - x**2 + 0.5 * x**4) / (1 + 0.5 * x**2))
    return np.where(f < f_low, 1e-30, s)


def colored_noise(n: int, fs: float, psd_fn=aligo_psd, rng=None, batch: int | None = None) -> np.ndarray:
    """Stationary Gaussian noise with one-sided PSD `psd_fn`, length n samples.

    Built in the frequency domain: each rFFT bin is complex Gaussian with
    E|X_k|^2 = N * fs * S(f_k) / 2 (numpy's unnormalised FFT convention).
    """
    rng = np.random.default_rng() if rng is None else rng
    shape = (n // 2 + 1,) if batch is None else (batch, n // 2 + 1)
    f = np.fft.rfftfreq(n, 1 / fs)
    sigma = np.sqrt(n * fs * psd_fn(f) / 4.0)
    X = sigma * (rng.standard_normal(shape) + 1j * rng.standard_normal(shape))
    X[..., 0] = 0.0
    return np.fft.irfft(X, n=n)


# --------------------------------------------------------------------------
# Compact binary coalescence waveform (toy IMR)
# --------------------------------------------------------------------------
def chirp_mass(m1: float, m2: float) -> float:
    return (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2


def f_isco(m_total: float) -> float:
    """GW frequency at the innermost stable circular orbit (Schwarzschild), Hz."""
    return 1.0 / (6**1.5 * np.pi * m_total * T_SUN)


def toy_imr_waveform(m1: float, m2: float, fs: float, f_low: float = 20.0, phi0: float = 0.0):
    """Toy inspiral-merger-ringdown strain (arbitrary amplitude).

    Inspiral: leading-order (Newtonian) post-Newtonian chirp. With tau the time
    to coalescence and Mc the chirp mass in seconds,
        f(tau)   = (1/pi) (5 / (256 tau))^(3/8) Mc^(-5/8)
        phi(tau) = -2 (tau / (5 Mc))^(5/8)
        A(tau)  ~ Mc^(5/3) f^(2/3)
    It is truncated at f_ISCO, then a short merger phase sweeps the frequency up
    to the quasi-normal ringdown frequency of the final black hole
    (f_rd ~ 15.6 kHz / (M_f / Msun) for spin ~0.7, quality factor Q ~ 3).

    Returns (h, t_merger_index): h is the plus polarisation and the index is the
    sample where the amplitude peaks.
    """
    dt = 1.0 / fs
    M = m1 + m2
    mc = chirp_mass(m1, m2) * T_SUN
    f_end = f_isco(M)

    # Inspiral: time to coalescence when the GW frequency equals f
    def tau_of_f(f):
        return (5.0 / 256.0) * mc ** (-5.0 / 3.0) * (np.pi * f) ** (-8.0 / 3.0)

    tau_start, tau_end = tau_of_f(f_low), tau_of_f(f_end)
    tau = np.arange(tau_start, tau_end, -dt)
    f_ins = (1 / np.pi) * (5.0 / (256.0 * tau)) ** 0.375 * mc ** (-0.625)
    phi_ins = -2.0 * (tau / (5.0 * mc)) ** 0.625
    a_ins = mc ** (5.0 / 3.0) * f_ins ** (2.0 / 3.0)

    # Merger: frequency ramps smoothly from f_ISCO to f_rd, amplitude rises ~1.4x
    m_final = 0.95 * M
    f_rd = 15560.0 / m_final
    q_rd = 3.0
    tau_damp = q_rd / (np.pi * f_rd)
    n_mrg = max(int(round(1.5 / f_rd * fs)), 4)
    s = np.linspace(0, 1, n_mrg, endpoint=False)
    smooth = 0.5 - 0.5 * np.cos(np.pi * s)
    f_mrg = f_ins[-1] + (f_rd - f_ins[-1]) * smooth
    a_mrg = a_ins[-1] * (1 + 0.4 * smooth)
    phi_mrg = phi_ins[-1] + 2 * np.pi * np.cumsum(f_mrg) * dt

    # Ringdown: damped sinusoid continuing phase and amplitude
    t_rd = np.arange(0, 8 * tau_damp, dt)
    a_rd = a_mrg[-1] * np.exp(-t_rd / tau_damp)
    phi_rd = phi_mrg[-1] + 2 * np.pi * f_rd * (t_rd + dt)

    amp = np.concatenate([a_ins, a_mrg, a_rd])
    phase = np.concatenate([phi_ins, phi_mrg, phi_rd]) + phi0
    h = amp * np.cos(phase)

    # Gentle taper at the start to avoid a step at f_low
    n_taper = min(len(h) // 10, int(0.1 * fs))
    if n_taper > 1:
        h[:n_taper] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(n_taper) / n_taper)
    return h, len(a_ins) + n_mrg


def waveform(m1, m2, fs, f_low=20.0, phi0=0.0, approximant: str = "toy"):
    """Dispatch to the toy model or (if available) PyCBC."""
    if approximant == "toy":
        return toy_imr_waveform(m1, m2, fs, f_low, phi0)
    from pycbc.waveform import get_td_waveform  # optional dependency

    hp, _ = get_td_waveform(approximant=approximant, mass1=m1, mass2=m2,
                            delta_t=1.0 / fs, f_lower=f_low, coa_phase=phi0)
    h = np.asarray(hp.data)
    return h, int(np.argmax(np.abs(h)))


# --------------------------------------------------------------------------
# Glitches (non-Gaussian transients that are NOT gravitational waves)
# --------------------------------------------------------------------------
def sine_gaussian(fs: float, f0: float, q: float, phi0: float = 0.0):
    """Sine-Gaussian burst, the standard model of short 'blip' glitches."""
    tau = q / (np.sqrt(2) * np.pi * f0)
    t = np.arange(-4 * tau, 4 * tau, 1 / fs)
    return np.exp(-(t / tau) ** 2) * np.cos(2 * np.pi * f0 * t + phi0)


# --------------------------------------------------------------------------
# Signal-to-noise ratio
# --------------------------------------------------------------------------
def optimal_snr(h: np.ndarray, fs: float, psd_fn=aligo_psd, f_low: float = 20.0) -> float:
    """rho^2 = 4 * integral_{f_low}^{f_Nyq} |h(f)|^2 / S(f) df."""
    n = len(h)
    hf = np.fft.rfft(h) / fs
    f = np.fft.rfftfreq(n, 1 / fs)
    df = fs / n
    band = f >= f_low
    return float(np.sqrt(4 * np.sum(np.abs(hf[band]) ** 2 / psd_fn(f[band])) * df))
