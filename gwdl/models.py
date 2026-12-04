"""Neural network detectors. Both take whitened strain of shape (B, N)."""
from __future__ import annotations

import torch
import torch.nn as nn


def conv_block(c_in, c_out, k, pool):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, padding=k // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.SiLU(),
        nn.Conv1d(c_out, c_out, k, padding=k // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.SiLU(),
        nn.MaxPool1d(pool),
    )


class CNN1D(nn.Module):
    """1D CNN on the raw whitened time series.

    In the spirit of George & Huerta (2018) "Deep Learning for real-time
    gravitational wave detection" and Gabbard et al. (2018): stacked
    convolutions act like a learned bank of matched filters, pooling gives
    invariance to the merger time.
    """

    def __init__(self, width: int = 16, dropout: float = 0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            conv_block(1, w, 31, 4),
            conv_block(w, 2 * w, 15, 4),
            conv_block(2 * w, 4 * w, 7, 4),
            conv_block(4 * w, 8 * w, 7, 2),
        )
        self.head = nn.Sequential(
            nn.Linear(16 * w, 64), nn.SiLU(), nn.Dropout(dropout), nn.Linear(64, 1)
        )

    def forward(self, x):
        z = self.features(x.unsqueeze(1))
        z = torch.cat([z.mean(-1), z.amax(-1)], dim=1)  # global avg + max pool
        return self.head(z).squeeze(1)


class SpectrogramCNN(nn.Module):
    """2D CNN on a log-magnitude STFT spectrogram computed on the fly.

    A chirp is a rising track in the time-frequency plane; a blip glitch is a
    short vertical blob. The image view makes that contrast explicit.
    """

    def __init__(self, fs: float = 2048.0, n_fft: int = 128, hop: int = 16,
                 f_max: float = 512.0, width: int = 16, dropout: float = 0.3):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.n_freq = int(f_max / (fs / n_fft)) + 1
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
        w = width

        def blk(ci, co):
            return nn.Sequential(
                nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.SiLU(),
                nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.SiLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(blk(1, w), blk(w, 2 * w), blk(2 * w, 4 * w), blk(4 * w, 8 * w))
        self.head = nn.Sequential(nn.Linear(16 * w, 64), nn.SiLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def spectrogram(self, x):
        s = torch.stft(x, self.n_fft, self.hop, window=self.window, return_complex=True)
        s = torch.log1p(s.abs()[:, : self.n_freq])  # (B, F, T)
        return (s - s.mean(dim=(1, 2), keepdim=True)) / (s.std(dim=(1, 2), keepdim=True) + 1e-6)

    def forward(self, x):
        z = self.features(self.spectrogram(x).unsqueeze(1))
        z = torch.cat([z.mean(dim=(2, 3)), z.amax(dim=(2, 3))], dim=1)
        return self.head(z).squeeze(1)


MODELS = {"cnn1d": CNN1D, "spec2d": SpectrogramCNN}


def build_model(name: str, **kw) -> nn.Module:
    return MODELS[name](**kw)


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
