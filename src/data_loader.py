"""
Deterministic DataLoaders for Office-31 and Office-Home benchmarks.

Implements standard ImageNet-1K preprocessing (Resize 256, CenterCrop/RandomCrop 224,
RandomHorizontalFlip for source training, and deterministic evaluation transforms)
with reproducible worker seeding across all n = 10 random seeds.
"""

import os
import random
from typing import Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def seed_worker(worker_id: int) -> None:
    """Ensures deterministic data loading across multi-worker PyTorch DataLoaders."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_transforms(is_train: bool = True) -> transforms.Compose:
    """Returns standard ResNet-50 preprocessing transforms."""
    if is_train:
        return transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_dataloaders(
    data_dir: str,
    domain: str,
    batch_size: int = 32,
    is_source: bool = True,
    val_split: float = 0.2,
    seed: int = 42,
    num_workers: int = 4,
) -> Union[Tuple[DataLoader, DataLoader], DataLoader]:
    """
    Constructs DataLoader(s) for a specified domain directory.

    Args:
        data_dir: Root benchmark directory (e.g., './data/office31').
        domain: Domain subfolder name (e.g., 'amazon', 'dslr', 'Art', 'Real World').
        batch_size: Mini-batch size (default: 32, Table 4).
        is_source: If True, returns (train_loader, eval_loader) where eval_loader
            passes deterministically over the full source domain for FFI auditing.
            If False, returns target_eval_loader (and infinite/cyclic batches during training).
        val_split: Reserved split ratio if internal validation splitting is desired.
        seed: Random seed for generator reproducibility.
        num_workers: Number of DataLoader subprocesses.

    Returns:
        (train_loader, eval_loader) if is_source=True, else target_loader.
    """
    domain_path = os.path.join(data_dir, domain)
    if not os.path.isdir(domain_path):
        raise FileNotFoundError(
            f"Domain directory not found: '{domain_path}'. "
            f"Verify dataset placement under '{data_dir}'."
        )

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_dataset = datasets.ImageFolder(root=domain_path, transform=get_transforms(is_train=True))
    eval_dataset = datasets.ImageFolder(root=domain_path, transform=get_transforms(is_train=False))

    if is_source:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=True,
            worker_init_fn=seed_worker,
            generator=generator,
        )
        # Full deterministic pass over source domain for clean Z^s feature extraction
        eval_loader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
        return train_loader, eval_loader

    target_loader = DataLoader(
        eval_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return target_loader


def get_target_train_loader(
    data_dir: str,
    domain: str,
    batch_size: int = 32,
    seed: int = 42,
    num_workers: int = 4,
) -> DataLoader:
    """Returns shuffled target-domain DataLoader (labels ignored during UDA training)."""
    domain_path = os.path.join(data_dir, domain)
    if not os.path.isdir(domain_path):
        raise FileNotFoundError(f"Target domain directory not found: '{domain_path}'")

    generator = torch.Generator()
    generator.manual_seed(seed + 1000)

    dataset = datasets.ImageFolder(root=domain_path, transform=get_transforms(is_train=True))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
