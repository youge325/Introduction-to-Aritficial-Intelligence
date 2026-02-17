from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


@dataclass
class DataConfig:
    batch_size: int = 128
    subset_train: Optional[int] = 10000
    subset_test: Optional[int] = 2000
    data_dir: str = "data"
    num_workers: int = 0
    seed: int = 42


def _build_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def _limit_dataset(dataset: datasets.MNIST, limit: Optional[int], seed: int) -> datasets.MNIST:
    if limit is None or limit >= len(dataset):
        return dataset
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:limit]
    return Subset(dataset, indices.tolist())


def get_dataloaders(config: DataConfig) -> Tuple[DataLoader, DataLoader]:
    root = Path(config.data_dir)
    root.mkdir(parents=True, exist_ok=True)

    transform = _build_transform()

    train_dataset = datasets.MNIST(
        root=root,
        train=True,
        download=True,
        transform=transform,
    )
    test_dataset = datasets.MNIST(
        root=root,
        train=False,
        download=True,
        transform=transform,
    )

    train_dataset = _limit_dataset(train_dataset, config.subset_train, config.seed)
    test_dataset = _limit_dataset(test_dataset, config.subset_test, config.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader
