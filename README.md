# 01 · Gravitational Wave Detection using Deep Learning

**Project page:** [docs/index.html](docs/index.html), published at https://pponetwothree.github.io/LIGO_01/ once GitHub Pages is enabled (Settings → Pages → branch `main`, folder `/docs`).

Train neural networks to find binary black hole (BBH) mergers buried in
LIGO-like detector noise, and compare them with the classical matched filter.

Everything runs on a laptop CPU in about 15–20 minutes. No dataset download is
needed: the training data is simulated on the fly, with a physically
calibrated noise model and a signal-to-noise ratio (SNR) you control.

![examples](results/examples.png)

## Quickstart

```bash
pip install -r requirements.txt

python -m gwdl.train --model cnn1d          # 1D CNN on the time series   (~8 min on CPU)
python -m gwdl.train --model spec2d         # 2D CNN on the spectrogram   (~8 min on CPU)
python -m gwdl.evaluate --runs runs/cnn1d runs/spec2d --matched-filter
python -m gwdl.scan --run runs/cnn1d --synthetic --snr 10     # sliding-window search
```

Plots and `metrics.json` land in `results/`. Trained checkpoints are included in
`runs/`, so you can skip straight to `evaluate` and `scan`.

## The physics in five steps

**1. The signal.** Two black holes spiral together, radiating gravitational
waves that carry away orbital energy. The orbit shrinks, so the wave
frequency *and* amplitude sweep upward: a **chirp**. To leading
(Newtonian) post-Newtonian order the frequency depends only on the
*chirp mass* $\mathcal{M} = (m_1 m_2)^{3/5}/(m_1+m_2)^{1/5}$:

$$f(\tau) = \frac{1}{\pi}\left(\frac{5}{256\,\tau}\right)^{3/8}\left(\frac{G\mathcal{M}}{c^3}\right)^{-5/8},$$

where $\tau$ is the time left until merger. The inspiral ends near the
innermost stable circular orbit, $f_\text{ISCO} \approx 4400\,\text{Hz}\,(M_\odot/M)$,
then the black holes merge and the remnant "rings down" like a struck bell
(a damped sinusoid at the quasi-normal-mode frequency, about 250 Hz for
GW150914). `gwdl/physics.py::toy_imr_waveform` stitches these three phases
together. It is a qualitative toy: swap in a real approximant with
`--approximant IMRPhenomD` if you install PyCBC.

**2. The noise.** LIGO measures strain $h \sim 10^{-21}$, far below the
instrument noise. The noise is coloured: seismic noise dominates below ~20 Hz,
thermal noise in the middle, and laser shot noise at high frequency. We use the
Advanced LIGO design power spectral density $S_n(f)$ (analytic fit, Ajith 2011)
and draw stationary Gaussian noise with exactly that spectrum.

**3. Whitening.** Dividing the data's Fourier transform by $\sqrt{S_n(f)}$
makes the noise white (equal power at every frequency) so that no frequency
band dominates. We then band-pass to 20–500 Hz, where BBH signals live. This is
the single most important preprocessing step, for networks and matched
filters alike. Whitened noise has unit variance, which also normalises the
network input.

**4. SNR.** Signal loudness is quoted as the optimal matched-filter SNR,
$\rho^2 = 4\int |\tilde h(f)|^2 / S_n(f)\,df$. Every injection is rescaled to a
chosen $\rho$ (measured over the 2 s window the network sees), so results can
be read as "how quiet a signal can each method find". LIGO's detection
threshold is roughly $\rho \approx 8$ per detector.

**5. Glitches.** Real detector noise is not Gaussian. Short instrumental
transients ("blip glitches", modelled here as sine-Gaussian bursts) appear in
25% of samples, in *both* classes. A detector must learn that a chirp is
different from any loud blob, which is where matched filters without signal
consistency vetoes fail.

## What the models see

Each sample is 2 s of whitened strain at 2048 Hz (4096 numbers), label 1 if a
BBH merger with masses 10–50 $M_\odot$ is present (merger 1.1–1.8 s into the
window), 0 otherwise.

| Model | Input | Idea | Params |
|---|---|---|---|
| `cnn1d` | raw time series | stacked 1D convolutions act like a learned template bank; global pooling makes it time-shift invariant (George & Huerta 2018, Gabbard et al. 2018) | 264k |
| `spec2d` | log STFT spectrogram (computed inside the model) | a chirp is a rising track in time–frequency, a glitch a short blob; image CNN | 310k |
| matched filter | whitened data | 66-template bank on a 4 $M_\odot$ mass grid, max over time and phase; the classical optimal detector in Gaussian noise | — |

Training simulates a fresh set of 8,000 samples every epoch (SNR uniform 5–20),
so the network never sees the same noise twice and cannot overfit.

## Results

Trained for 12 epochs on CPU (about 15 minutes for both models in parallel).
Test set: 3,000 noise-only samples (25% containing glitches) and 400 signals at
each SNR. Numbers below are detection efficiency (fraction of signals found)
at a false-alarm probability of 1% per 2 s window.

**Threshold set on Gaussian noise only** (the textbook setting):

| SNR | 4 | 6 | 8 | 10 | 12+ |
|---|---|---|---|---|---|
| cnn1d | 0.10 | 0.66 | 0.95 | 0.99 | 1.00 |
| spec2d | 0.08 | 0.57 | 0.95 | 0.99 | 1.00 |
| matched filter | 0.28 | 0.74 | 0.99 | 1.00 | 1.00 |

**Threshold set on realistic background with glitches:**

| SNR | 4 | 6 | 8 | 10 | 12 | 15 | 20 |
|---|---|---|---|---|---|---|---|
| cnn1d | 0.09 | 0.61 | 0.94 | 0.99 | 1.00 | 1.00 | 1.00 |
| spec2d | 0.07 | 0.57 | 0.95 | 0.99 | 1.00 | 1.00 | 1.00 |
| matched filter | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.03 | 0.90 |

![efficiency](results/efficiency_vs_snr.png)

What this shows:

- **In Gaussian noise the matched filter wins**, as theory says it must: it is
  the optimal detector for a known signal in Gaussian noise. The CNNs come
  close (both above 95% at SNR 8), which is the classic result of Gabbard et
  al. (2018).
- **With glitches the bare matched filter collapses.** A loud blip correlates
  with some template, so to keep false alarms at 1% its threshold must sit
  above the glitch population, and it then misses almost every signal below
  SNR 20. The CNNs learned what a chirp *looks like* and barely notice the
  glitches (glitch samples trigger them 1.5% of the time vs 3.6% for the
  matched filter at its much higher threshold). Real pipelines rescue the
  matched filter with a chi-squared signal-consistency veto; adding one in
  `matched_filter.py` is a great exercise.
- AUC over all SNRs: cnn1d 0.946, spec2d 0.940, matched filter 0.837.
  Accuracy at a 0.5 threshold: cnn1d 90.3%, spec2d 89.8% (pooled over SNR
  4–20, the SNR 4 signals are nearly invisible and drag it down).

Sliding the 1D CNN across a 64 s synthetic stream with a GW150914-like
injection at SNR 10 gives a score of 1.00 at the event and a median of 0.02
elsewhere:

![scan](results/scan_synthetic_cnn1d.png)

Note the few bumps to ~0.5 elsewhere: in a real search, the background rate of
such bumps is what sets the false-alarm rate, so you need to scan lots of noise
to say how significant a trigger is.

## Project layout

```
gwdl/
  physics.py         aLIGO PSD, coloured noise, toy IMR chirp, sine-Gaussian glitch, optimal SNR
  data.py            injection, whitening, band-pass, batch simulator, fixed test set
  models.py          CNN1D and SpectrogramCNN (PyTorch)
  matched_filter.py  template bank + FFT matched filter baseline
  train.py           training loop (AdamW + one-cycle LR, on-the-fly data)
  evaluate.py        ROC, efficiency vs SNR, glitch false alarms, example plots
  scan.py            sliding-window search over a long stream (synthetic or real GWOSC data)
runs/                trained checkpoints and training histories
results/             plots and metrics.json
```

Useful knobs (`python -m gwdl.train -h` for all): `--epochs`, `--n-train`,
`--snr-min/--snr-max` (try a curriculum: train on loud signals first, then
quiet ones), `--p-glitch`, `--width`, `--approximant`, `--device cuda`.

## Real LIGO data

```bash
pip install gwpy gwosc
python -m gwdl.scan --run runs/cnn1d --event GW150914 --detector H1
```

This downloads 64 s of open data around the event from the Gravitational
Wave Open Science Center, estimates the PSD from the data (Welch, median
average), whitens it the same way as training, and slides the network across
it. Expect the toy waveform to transfer imperfectly: real noise has lines and
non-stationarity, and real signals include higher-order post-Newtonian
effects. Retraining with `--approximant IMRPhenomD` (PyCBC) and real noise
segments is the natural next step.

## Ideas to extend

- **Two detectors.** Stack H1 and L1 as two input channels with a random
  0–10 ms time delay; coincidence is what makes real detections convincing.
- **Real noise.** Replace `colored_noise` with random stretches of O3 GWOSC
  data, which contain real lines and glitches.
- **G2Net.** The Kaggle G2Net challenge (2021) has 560k simulated 3-detector
  samples; `data.whiten` + `models.CNN1D(...)` with 3 input channels is a solid
  baseline there.
- **Parameter estimation.** Add a regression head for chirp mass and merger time.
- **Calibrated significance.** Convert the score threshold into a false-alarm
  *rate* (per month) by scanning long stretches of noise with `scan.py`.

## References

- B. P. Abbott et al., *Observation of Gravitational Waves from a Binary Black Hole Merger*, PRL 116, 061102 (2016)
- D. George & E. A. Huerta, *Deep Learning for real-time gravitational wave detection and parameter estimation*, Phys. Lett. B 778, 64 (2018)
- H. Gabbard et al., *Matching matched filtering with deep networks for gravitational-wave astronomy*, PRL 120, 141103 (2018)
- P. Ajith, *Addressing the spin question in gravitational-wave searches*, PRD 84, 084037 (2011) (aLIGO PSD fit)
- B. P. Abbott et al., *A guide to LIGO–Virgo detector noise and extraction of transient gravitational-wave signals*, CQG 37, 055002 (2020)
