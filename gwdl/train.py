"""Train a detector.

    python -m gwdl.train --model cnn1d
    python -m gwdl.train --model spec2d --epochs 15 --n-train 20000

Fresh training data is simulated every epoch (cheap here, and it prevents
overfitting to a fixed noise realisation). Validation data is fixed.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from .data import SimConfig, generate_batch
from .models import build_model, count_params


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def predict(model, x: np.ndarray, device, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for s in range(0, len(x), batch):
        xb = torch.from_numpy(x[s:s + batch]).to(device)
        out.append(torch.sigmoid(model(xb)).float().cpu().numpy())
    return np.concatenate(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=["cnn1d", "spec2d"], default="cnn1d")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--n-train", type=int, default=8000, help="samples simulated per epoch")
    p.add_argument("--n-val", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--width", type=int, default=16, help="channel width multiplier")
    p.add_argument("--snr-min", type=float, default=5.0)
    p.add_argument("--snr-max", type=float, default=20.0)
    p.add_argument("--p-glitch", type=float, default=0.25)
    p.add_argument("--approximant", default="toy", help="'toy' or a PyCBC approximant, e.g. IMRPhenomD")
    p.add_argument("--fixed-train", action="store_true", help="reuse one training set every epoch")
    p.add_argument("--out", default=None, help="run directory (default runs/<model>)")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    device = get_device(a.device)
    out = Path(a.out or f"runs/{a.model}")
    out.mkdir(parents=True, exist_ok=True)

    cfg = SimConfig(snr_min=a.snr_min, snr_max=a.snr_max, p_glitch=a.p_glitch, approximant=a.approximant)
    model = build_model(a.model, width=a.width).to(device)
    print(f"model={a.model} params={count_params(model):,} device={device}")

    x_val, y_val, _ = generate_batch(a.n_val, cfg, np.random.default_rng(10_000 + a.seed))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = int(np.ceil(a.n_train / a.batch_size))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * steps_per_epoch)
    loss_fn = nn.BCEWithLogitsLoss()

    history, best_auc = [], -1.0
    x_tr = y_tr = None
    for epoch in range(1, a.epochs + 1):
        t0 = time.time()
        if x_tr is None or not a.fixed_train:
            x_tr, y_tr, _ = generate_batch(a.n_train, cfg, rng)
        t_sim = time.time() - t0

        model.train()
        perm = rng.permutation(len(x_tr))
        tot = 0.0
        for s in range(0, len(perm), a.batch_size):
            idx = perm[s:s + a.batch_size]
            xb = torch.from_numpy(x_tr[idx]).to(device)
            yb = torch.from_numpy(y_tr[idx]).to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(idx)

        pv = predict(model, x_val, device)
        val_loss = float(nn.functional.binary_cross_entropy(torch.tensor(pv).clamp(1e-7, 1 - 1e-7), torch.tensor(y_val)))
        auc = float(roc_auc_score(y_val, pv))
        acc = float(((pv > 0.5) == y_val).mean())
        rec = dict(epoch=epoch, train_loss=tot / len(perm), val_loss=val_loss, val_auc=auc, val_acc=acc,
                   sec=time.time() - t0, sim_sec=t_sim)
        history.append(rec)
        print(f"epoch {epoch:3d}  train_loss {rec['train_loss']:.4f}  val_loss {val_loss:.4f}  "
              f"val_auc {auc:.4f}  val_acc {acc:.4f}  ({rec['sec']:.0f}s)", flush=True)
        if auc > best_auc:
            best_auc = auc
            torch.save({"model": a.model, "width": a.width, "state_dict": model.state_dict(),
                        "sim_config": cfg.to_dict(), "epoch": epoch}, out / "model.pt")

    (out / "history.json").write_text(json.dumps({"args": vars(a), "history": history}, indent=2))
    print(f"best val AUC {best_auc:.4f}; checkpoint at {out / 'model.pt'}")


if __name__ == "__main__":
    main()
