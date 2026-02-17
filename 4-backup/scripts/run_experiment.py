import json
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_digits
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


RANDOM_SEED = 42
BATCH_SIZE = 128
EPOCHS = 60
LEARNING_RATE = 1e-3
NORMAL_CLASS = 1
RESULTS_DIR = Path(__file__).resolve().parent.parent / "reports"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


class Autoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 16) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(x)
        reconstruction = self.decoder(latent)
        return reconstruction


def get_loss_function(name: str):
    name = name.lower()
    if name == "mse":
        return nn.MSELoss()
    if name == "mae":
        return nn.L1Loss()
    if name == "huber":
        return nn.SmoothL1Loss(beta=1.0)
    if name == "logcosh":
        def log_cosh(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            diff = pred - target
            return torch.mean(torch.log(torch.cosh(diff + 1e-12)))

        return log_cosh
    raise ValueError(f"Unknown loss function: {name}")


def prepare_data() -> Dict[str, np.ndarray]:
    digits = load_digits()
    X = digits.data.astype(np.float32)
    y = digits.target

    normal_mask = y == NORMAL_CLASS
    anomaly_mask = ~normal_mask

    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X[normal_mask])
    X_anom = scaler.transform(X[anomaly_mask])

    X_train_norm, X_temp_norm = train_test_split(
        X_norm, test_size=0.4, random_state=RANDOM_SEED
    )
    X_val_norm, X_test_norm = train_test_split(
        X_temp_norm, test_size=0.5, random_state=RANDOM_SEED
    )
    X_val_anom, X_test_anom = train_test_split(
        X_anom, test_size=0.5, random_state=RANDOM_SEED
    )

    return {
        "train_norm": X_train_norm,
        "val_norm": X_val_norm,
        "test_norm": X_test_norm,
        "val_anom": X_val_anom,
        "test_anom": X_test_anom,
        "input_dim": X.shape[1],
    }


def build_dataloader(train_data: np.ndarray) -> DataLoader:
    tensor = torch.from_numpy(train_data)
    dataset = TensorDataset(tensor)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)
    return loader


def compute_reconstruction_errors(
    model: nn.Module, data: np.ndarray, loss_name: str
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(data).to(DEVICE)
        reconstruction = model(tensor)
        diff = reconstruction - tensor
        if loss_name == "mse":
            losses = torch.mean(diff ** 2, dim=1)
        elif loss_name == "mae":
            losses = torch.mean(torch.abs(diff), dim=1)
        elif loss_name == "huber":
            delta = 1.0
            abs_diff = torch.abs(diff)
            quadratic = torch.minimum(abs_diff, torch.tensor(delta, device=DEVICE))
            linear = abs_diff - quadratic
            losses = torch.mean(0.5 * quadratic ** 2 + delta * linear, dim=1)
        elif loss_name == "logcosh":
            losses = torch.mean(torch.log(torch.cosh(diff + 1e-12)), dim=1)
        else:
            raise ValueError(f"Unknown loss function: {loss_name}")
    return losses.cpu().numpy()


def train_model(
    loader: DataLoader, input_dim: int, loss_name: str
) -> Tuple[nn.Module, np.ndarray]:
    model = Autoencoder(input_dim=input_dim, latent_dim=16).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    loss_fn = get_loss_function(loss_name)
    history = []
    for epoch in range(EPOCHS):
        batch_losses = []
        model.train()
        for (batch,) in loader:
            batch = batch.to(DEVICE)
            optimizer.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            optimizer.step()
            batch_losses.append(loss.item())
        epoch_loss = float(np.mean(batch_losses))
        history.append(epoch_loss)
    return model, np.asarray(history)


def evaluate_model(model: nn.Module, datasets: Dict[str, np.ndarray], loss_name: str) -> Dict[str, float]:
    train_errors = compute_reconstruction_errors(model, datasets["train_norm"], loss_name)
    threshold = np.percentile(train_errors, 95)

    test_data = np.concatenate([datasets["test_norm"], datasets["test_anom"]], axis=0)
    test_labels = np.concatenate(
        [np.zeros(len(datasets["test_norm"]), dtype=int), np.ones(len(datasets["test_anom"]), dtype=int)],
        axis=0,
    )
    test_errors = compute_reconstruction_errors(model, test_data, loss_name)
    predictions = (test_errors > threshold).astype(int)

    precision = precision_score(test_labels, predictions)
    recall = recall_score(test_labels, predictions)
    auc = roc_auc_score(test_labels, test_errors)

    return {
        "precision": float(precision),
        "recall": float(recall),
        "auc": float(auc),
        "threshold": float(threshold),
        "train_errors": train_errors,
        "test_errors": test_errors,
        "test_labels": test_labels,
    }


def main() -> None:
    datasets = prepare_data()
    loader = build_dataloader(datasets["train_norm"])
    metrics_records = []
    histories = {}
    results = {}

    for loss_name in ["mse", "mae", "huber"]:
        model, history = train_model(loader, datasets["input_dim"], loss_name)
        evaluation = evaluate_model(model, datasets, loss_name)
        histories[loss_name] = history
        results[loss_name] = evaluation
        metrics_records.append(
            {
                "Loss": loss_name.upper(),
                "Precision": evaluation["precision"],
                "Recall": evaluation["recall"],
                "AUC": evaluation["auc"],
                "Threshold": evaluation["threshold"],
            }
        )
        print(
            f"{loss_name.upper()} -> Precision: {evaluation['precision']:.3f}, "
            f"Recall: {evaluation['recall']:.3f}, AUC: {evaluation['auc']:.3f}, "
            f"Threshold: {evaluation['threshold']:.4f}"
        )

    metrics_df = pd.DataFrame(metrics_records).set_index("Loss")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / "metrics.csv"
    metrics_df.to_csv(metrics_path)

    history_path = RESULTS_DIR / "histories.json"
    json.dump({k: v.tolist() for k, v in histories.items()}, history_path.open("w"), indent=2)

    errors_path = RESULTS_DIR / "errors.json"
    json.dump(
        {k: {"errors": v["test_errors"].tolist(), "labels": v["test_labels"].tolist()} for k, v in results.items()},
        errors_path.open("w"),
        indent=2,
    )

    plt.figure(figsize=(8, 5))
    for loss_name, history in histories.items():
        plt.plot(history, label=loss_name.upper())
    plt.xlabel("Epoch")
    plt.ylabel("Training reconstruction loss")
    plt.title("Training curves across loss functions")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "training_curves.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    main()
