from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Dict, List

import torch
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class TrainConfig:
    epochs: int = 4
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cpu"
    grad_clip: float = 1.0


@torch.no_grad()
def _compute_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: TrainConfig,
) -> Dict[str, List[float]]:
    device = torch.device(config.device)
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time": [],
    }

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        train_acc = 0.0
        num_batches = 0
        start = perf_counter()

        for inputs, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, targets)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip)
            optimizer.step()

            train_loss += loss.item()
            train_acc += _compute_accuracy(logits.detach(), targets)
            num_batches += 1

        avg_train_loss = train_loss / num_batches
        avg_train_acc = train_acc / num_batches

        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        val_batches = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(device)
                targets = targets.to(device)

                logits = model(inputs)
                loss = criterion(logits, targets)
                val_loss += loss.item()
                val_acc += _compute_accuracy(logits, targets)
                val_batches += 1

        avg_val_loss = val_loss / val_batches
        avg_val_acc = val_acc / val_batches
        end = perf_counter()

        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(avg_train_acc)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(avg_val_acc)
        history["epoch_time"].append(end - start)

        print(
            f"Epoch {epoch}/{config.epochs} | "
            f"Train Loss: {avg_train_loss:.4f} | Train Acc: {avg_train_acc:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | Val Acc: {avg_val_acc:.4f}"
        )

    return history
