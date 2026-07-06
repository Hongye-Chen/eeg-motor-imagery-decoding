"""Deep-learning training utilities for the EEGNet baseline.

Kept separate from the classical pipeline so the traditional path never imports
torch. Everything torch-related is imported lazily inside functions, so
``import eeg_bci`` stays cheap and the CSP + LDA workflow does not depend on a
deep-learning stack.

The training loop is a small, explicit PyTorch loop around braindecode's
``EEGNetv4`` model (built in :func:`eeg_bci.models.build_eegnet`). braindecode
models output logits, so we optimise :class:`torch.nn.CrossEntropyLoss`. A
validation set carved from the *training session only* drives early stopping and
best-weight restoration; the held-out test session is never touched during
training, preserving the leakage-free cross-session protocol.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def resolve_device(requested: str = "auto") -> str:
    """Return a concrete torch device string ("cuda" or "cpu")."""
    import torch

    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
    return requested


def set_seeds(seed: int, cuda: bool) -> None:
    """Seed Python/NumPy/torch and prefer deterministic cuDNN where feasible."""
    import random

    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)
        # Soft determinism: reproducible without risking "no deterministic algo" errors.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # braindecode's helper (best-effort; safe if the signature differs by version).
    try:
        from braindecode.util import set_random_seeds

        set_random_seeds(seed=seed, cuda=cuda)
    except Exception:
        pass


def standardize_by_train(X_train, X_val, X_test, eps: float = 1e-7):
    """Per-channel z-score using **training** statistics only (leakage-free).

    Stats are computed over trials and time for each EEG channel on ``X_train``
    and then applied unchanged to ``X_val`` and ``X_test``. EEG epochs are on a
    micro-volt scale, so this input scaling is important for stable NN training;
    it uses no validation/test information.
    """
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + eps

    def _z(arr):
        return ((arr - mean) / std).astype("float32")

    return _z(X_train), _z(X_val), _z(X_test)


def train_eegnet(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    *,
    device: str = "cuda",
    max_epochs: int = 300,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 75,
    monitor: str = "val_acc",
    seed: int = 42,
):
    """Train EEGNet with AdamW + early stopping on a validation metric.

    ``monitor`` selects the model-selection / early-stopping signal:
    ``"val_acc"`` (maximise, default) or ``"val_loss"`` (minimise). Validation
    accuracy is the more reliable signal on this small, noisy validation set: the
    cross-entropy val loss bottoms out very early and then rises even while
    accuracy keeps improving, so selecting on val loss restores an undertrained
    model.

    Returns ``(model, history, best_epoch)`` where ``model`` has the best-monitored
    weights restored and ``history`` is a list of per-epoch dicts with
    ``train_loss/train_acc/val_loss/val_acc``.
    """
    if monitor not in {"val_acc", "val_loss"}:
        raise ValueError(f"monitor must be 'val_acc' or 'val_loss', got {monitor!r}.")
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    generator = torch.Generator()
    generator.manual_seed(seed)

    def _loader(features, labels, shuffle):
        dataset = TensorDataset(
            torch.as_tensor(features, dtype=torch.float32),
            torch.as_tensor(labels, dtype=torch.long),
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            drop_last=False,
            generator=generator if shuffle else None,
        )

    train_loader = _loader(X_train, y_train, shuffle=True)
    val_loader = _loader(X_val, y_val, shuffle=False)

    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    def _best_state():
        return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    maximize = monitor == "val_acc"

    def _improved(score: float, best: float) -> bool:
        return score > best + 1e-5 if maximize else score < best - 1e-5

    history: list[dict] = []
    best_score = -float("inf") if maximize else float("inf")
    best_epoch = 0
    best_state = _best_state()
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss_sum, tr_correct, tr_n = 0.0, 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss_sum += loss.item() * xb.size(0)
            tr_correct += int((logits.argmax(1) == yb).sum().item())
            tr_n += int(xb.size(0))

        model.eval()
        va_loss_sum, va_correct, va_n = 0.0, 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                va_loss_sum += loss.item() * xb.size(0)
                va_correct += int((logits.argmax(1) == yb).sum().item())
                va_n += int(xb.size(0))

        record = {
            "epoch": epoch,
            "train_loss": tr_loss_sum / max(tr_n, 1),
            "train_acc": tr_correct / max(tr_n, 1),
            "val_loss": va_loss_sum / max(va_n, 1),
            "val_acc": va_correct / max(va_n, 1),
        }
        history.append(record)

        score = record[monitor]
        if _improved(score, best_score):
            best_score = score
            best_epoch = epoch
            best_state = _best_state()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model, history, best_epoch


def predict_eegnet(model, X, *, device: str = "cuda", batch_size: int = 256):
    """Return predicted class codes (argmax over logits) for ``X``."""
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    model = model.to(device)
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
    )
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for (xb,) in loader:
            logits = model(xb.to(device))
            preds.append(logits.argmax(1).cpu().numpy())
    return np.concatenate(preds)


def save_training_log_csv(history: Sequence[dict], path) -> Path:
    """Write the full per-epoch training curve as CSV."""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        for record in history:
            writer.writerow(
                [
                    int(record["epoch"]),
                    f"{record['train_loss']:.6f}",
                    f"{record['train_acc']:.6f}",
                    f"{record['val_loss']:.6f}",
                    f"{record['val_acc']:.6f}",
                ]
            )
    return path


def plot_training_curve(
    history: Sequence[dict],
    path,
    *,
    best_epoch: Optional[int] = None,
    title: str = "EEGNet training",
) -> Path:
    """Save a two-panel training curve (loss and accuracy vs epoch)."""
    import matplotlib

    matplotlib.use("Agg")  # headless / no GUI
    import matplotlib.pyplot as plt

    epochs = [h["epoch"] for h in history]
    tr_loss = [h["train_loss"] for h in history]
    va_loss = [h["val_loss"] for h in history]
    tr_acc = [h["train_acc"] for h in history]
    va_acc = [h["val_acc"] for h in history]

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10.0, 4.2))
    ax_loss.plot(epochs, tr_loss, label="train", color="tab:blue")
    ax_loss.plot(epochs, va_loss, label="val", color="tab:orange")
    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Loss (cross-entropy)")
    ax_loss.set_title("Loss")
    ax_loss.grid(alpha=0.3)
    ax_loss.legend(fontsize=8)

    ax_acc.plot(epochs, tr_acc, label="train", color="tab:blue")
    ax_acc.plot(epochs, va_acc, label="val", color="tab:orange")
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_ylim(0.0, 1.0)
    ax_acc.set_title("Accuracy")
    ax_acc.grid(alpha=0.3)
    ax_acc.legend(fontsize=8)

    if best_epoch:
        for ax in (ax_loss, ax_acc):
            ax.axvline(best_epoch, ls="--", lw=1.0, color="grey", label=f"best epoch = {best_epoch}")
        ax_acc.legend(fontsize=8)

    fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
