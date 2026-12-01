"""Training utilities for the EEGNet baseline.

Torch imports remain local so the classical pipeline does not require the
deep-learning stack.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def resolve_device(requested: str = "auto") -> str:
    """Resolve ``"auto"``, rejecting unavailable CUDA requests."""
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
        # Avoid nondeterministic cuDNN algorithm selection.
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # Keep braindecode's RNG state aligned with the other libraries.
    try:
        from braindecode.util import set_random_seeds

        set_random_seeds(seed=seed, cuda=cuda)
    except Exception:
        pass


def standardize_by_train(X_train, X_val, X_test, eps: float = 1e-7):
    """Standardize every split with per-channel training statistics."""
    mean = X_train.mean(axis=(0, 2), keepdims=True)
    std = X_train.std(axis=(0, 2), keepdims=True) + eps

    def _z(arr):
        return ((arr - mean) / std).astype("float32")

    return _z(X_train), _z(X_val), _z(X_test)


def check_selection_window(max_epochs: int, select_after: int, min_epochs: int) -> None:
    """Reject selection windows that leave no selectable epoch or an unreachable minimum."""
    if select_after >= max_epochs:
        raise ValueError(f"select_after ({select_after}) must be smaller than max_epochs ({max_epochs}).")
    if min_epochs > max_epochs:
        raise ValueError(f"min_epochs ({min_epochs}) must not exceed max_epochs ({max_epochs}).")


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
    bn_recalibrate: bool = False,
    select_after: int = 20,
    min_epochs: int = 100,
):
    """Train EEGNet and restore the best validation checkpoint.

    ``monitor`` may be ``"val_acc"`` (maximized) or ``"val_loss"`` (minimized).
    Epochs ``1..select_after`` are trained but never selected, and early stopping
    cannot end training before ``min_epochs``. With ``bn_recalibrate``, BatchNorm
    running statistics are recomputed from ``X_train`` before every validation pass.
    Returns ``(model, history, best_epoch)``.
    """
    if monitor not in {"val_acc", "val_loss"}:
        raise ValueError(f"monitor must be 'val_acc' or 'val_loss', got {monitor!r}.")
    check_selection_window(max_epochs, select_after, min_epochs)
    import torch
    from torch import nn
    from torch.nn.modules.batchnorm import _BatchNorm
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

    X_recal = torch.as_tensor(X_train, dtype=torch.float32)
    bn_layers = [m for m in model.modules() if isinstance(m, _BatchNorm)]

    def _recalibrate_bn():
        model.eval()
        saved_momenta = []
        for layer in bn_layers:
            layer.train()
            saved_momenta.append(layer.momentum)
            layer.reset_running_stats()
            layer.momentum = None
        # Slice directly: iterating a DataLoader draws from the global RNG and
        # would shift later dropout masks.
        with torch.no_grad():
            for start in range(0, X_recal.shape[0], batch_size):
                model(X_recal[start : start + batch_size].to(device))
        for layer, momentum in zip(bn_layers, saved_momenta):
            layer.momentum = momentum
        model.eval()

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

        if bn_recalibrate:
            _recalibrate_bn()
        model.eval()
        va_loss_sum, va_correct, va_n = 0.0, 0, 0
        va_preds = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                preds = logits.argmax(1)
                va_loss_sum += loss.item() * xb.size(0)
                va_correct += int((preds == yb).sum().item())
                va_n += int(xb.size(0))
                va_preds.append(preds.cpu())
        va_top_count = int(torch.bincount(torch.cat(va_preds)).max().item())

        record = {
            "epoch": epoch,
            "train_loss": tr_loss_sum / max(tr_n, 1),
            "train_acc": tr_correct / max(tr_n, 1),
            "val_loss": va_loss_sum / max(va_n, 1),
            "val_acc": va_correct / max(va_n, 1),
            "val_top_class_share": va_top_count / max(va_n, 1),
        }
        history.append(record)

        if epoch <= select_after:
            continue
        score = record[monitor]
        if _improved(score, best_score):
            best_score = score
            best_epoch = epoch
            best_state = _best_state()
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience and epoch >= min_epochs:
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
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "val_top_class_share"])
        for record in history:
            writer.writerow(
                [
                    int(record["epoch"]),
                    f"{record['train_loss']:.6f}",
                    f"{record['train_acc']:.6f}",
                    f"{record['val_loss']:.6f}",
                    f"{record['val_acc']:.6f}",
                    f"{record['val_top_class_share']:.6f}",
                ]
            )
    return path
