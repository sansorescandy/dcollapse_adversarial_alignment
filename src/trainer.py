"""
Training, Unsupervised Target-Entropy Model Selection (Eq. 11), and Oracle-Gap Tracking.

Implements:
    - Deterministic seeding across Python, NumPy, PyTorch CPU/CUDA, and cuDNN
    - Source-Only training (differential LR: 0.001 backbone, 0.01 classifier)
    - DANN & CDAN adversarial training (uniform LR: 0.001 across all modules, constant schedule)
    - Per-epoch evaluation of:
        * Source validation accuracy
        * Target Shannon entropy H(theta) (Eq. 11) for label-free checkpoint selection
        * Silent Oracle target accuracy tracking (to quantify Oracle Gap delta = Acc_oracle - Acc_theta*)
    - Post-training spectral geometry auditing (FFI, erank, DR) strictly on Z^s
"""

import copy
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .metrics import compute_ffi


def set_deterministic_seed(seed: int) -> None:
    """Configures full determinism across random number generators and CUDA backends."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@torch.no_grad()
def extract_features_and_evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Runs a deterministic inference pass over a DataLoader to extract d=256 embeddings,
    ground-truth labels, top-1 accuracy (%), and mean prediction Shannon entropy.
    """
    model.eval()
    all_features: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []
    total_correct = 0
    total_samples = 0
    total_entropy = 0.0

    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits, _, z = model(inputs, alpha=0.0)
        probs = F.softmax(logits, dim=-1)

        # Equation (11): Shannon entropy per sample
        sample_entropy = -torch.sum(probs * torch.log(probs + eps), dim=-1)
        total_entropy += float(sample_entropy.sum().item())

        preds = torch.argmax(logits, dim=-1)
        total_correct += int((preds == labels).sum().item())
        total_samples += int(labels.size(0))

        all_features.append(z.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    Z = np.vstack(all_features)
    y = np.concatenate(all_labels)
    accuracy = 100.0 * total_correct / max(total_samples, 1)
    mean_entropy = total_entropy / max(total_samples, 1)

    metrics = {
        "accuracy": float(accuracy),
        "entropy": float(mean_entropy),
    }
    return Z, y, metrics


def build_optimizer(model: nn.Module, method: str) -> torch.optim.Optimizer:
    """
    Constructs SGD optimizer matching Table 4 hyperparameters:
        - Momentum = 0.9, Weight Decay = 5e-4, Constant LR schedule
        - Source-Only: LR = 0.001 (backbone), LR = 0.01 (classifier)
        - DANN / CDAN: LR = 0.001 (uniform across all modules)
    """
    if method == "Source":
        param_groups = [
            {"params": model.backbone.parameters(), "lr": 0.001},
            {"params": model.classifier.parameters(), "lr": 0.01},
        ]
    elif method in {"DANN", "CDAN"}:
        param_groups = [
            {"params": model.backbone.parameters(), "lr": 0.001},
            {"params": model.classifier.parameters(), "lr": 0.001},
            {"params": model.discriminator.parameters(), "lr": 0.001},
        ]
    else:
        raise ValueError(f"Unsupported method '{method}'. Expected one of ['Source', 'DANN', 'CDAN'].")

    return torch.optim.SGD(param_groups, momentum=0.9, weight_decay=5e-4)


def train_and_evaluate(
    model: nn.Module,
    method: str,
    src_train_loader: DataLoader,
    src_eval_loader: DataLoader,
    tgt_train_loader: DataLoader,
    tgt_eval_loader: DataLoader,
    device: torch.device,
    epochs: int = 50,
    checkpoint_path: str = "./checkpoints/best_model.pth",
    history_path: str = "./logs/history.csv",
) -> Dict[str, float]:
    """
    Executes 50-epoch training, selects theta* via minimum target entropy (Eq. 11),
    tracks silent oracle accuracy, and audits source-domain geometry at theta*.
    """
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    os.makedirs(os.path.dirname(history_path), exist_ok=True)

    optimizer = build_optimizer(model, method)
    cls_criterion = nn.CrossEntropyLoss()
    dom_criterion = nn.BCEWithLogitsLoss()

    best_entropy = float("inf")
    best_epoch = 1
    best_state_dict = copy.deepcopy(model.state_dict())

    oracle_acc = 0.0
    oracle_epoch = 1
    history_records: List[Dict[str, float]] = []

    len_src = len(src_train_loader)
    len_tgt = len(tgt_train_loader)
    steps_per_epoch = max(len_src, len_tgt)
    total_steps = epochs * steps_per_epoch

    for epoch in range(1, epochs + 1):
        model.train()
        iter_src = iter(src_train_loader)
        iter_tgt = iter(tgt_train_loader)

        running_cls_loss = 0.0
        running_dom_loss = 0.0

        for step in range(steps_per_epoch):
            global_step = (epoch - 1) * steps_per_epoch + step
            p = float(global_step) / float(max(total_steps, 1))
            # Standard Ganin et al. (2016) progressive GRL schedule
            alpha = 2.0 / (1.0 + np.exp(-10.0 * p)) - 1.0

            try:
                x_s, y_s = next(iter_src)
            except StopIteration:
                iter_src = iter(src_train_loader)
                x_s, y_s = next(iter_src)

            x_s = x_s.to(device, non_blocking=True)
            y_s = y_s.to(device, non_blocking=True)

            optimizer.zero_grad()

            if method == "Source":
                logits_s, _, _ = model(x_s, alpha=0.0)
                loss_cls = cls_criterion(logits_s, y_s)
                loss_dom = torch.tensor(0.0, device=device)
                total_loss = loss_cls
            else:
                try:
                    x_t, _ = next(iter_tgt)
                except StopIteration:
                    iter_tgt = iter(tgt_train_loader)
                    x_t, _ = next(iter_tgt)

                x_t = x_t.to(device, non_blocking=True)
                batch_s = x_s.size(0)
                batch_t = x_t.size(0)

                x_cat = torch.cat([x_s, x_t], dim=0)
                logits_cat, dom_logits_cat, _ = model(x_cat, alpha=alpha)

                logits_s = logits_cat[:batch_s]
                loss_cls = cls_criterion(logits_s, y_s)

                dom_labels = torch.cat([
                    torch.ones(batch_s, 1, device=device),
                    torch.zeros(batch_t, 1, device=device),
                ], dim=0)
                loss_dom = dom_criterion(dom_logits_cat, dom_labels)
                total_loss = loss_cls + loss_dom

            total_loss.backward()
            optimizer.step()

            running_cls_loss += float(loss_cls.item())
            running_dom_loss += float(loss_dom.item())

        mean_cls_loss = running_cls_loss / steps_per_epoch
        mean_dom_loss = running_dom_loss / steps_per_epoch

        # Epoch-end unsupervised validation (no target labels used for selection)
        _, _, src_eval = extract_features_and_evaluate(model, src_eval_loader, device)
        _, _, tgt_eval = extract_features_and_evaluate(model, tgt_eval_loader, device)

        val_src_acc = src_eval["accuracy"]
        val_tgt_entropy = tgt_eval["entropy"]
        val_tgt_acc = tgt_eval["accuracy"]

        # Unsupervised checkpoint selection via minimum target Shannon entropy (Eq. 11)
        if val_tgt_entropy < best_entropy:
            best_entropy = val_tgt_entropy
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            torch.save(best_state_dict, checkpoint_path)

        # Silent Oracle tracking (for post-hoc Oracle Gap analysis only)
        if val_tgt_acc > oracle_acc:
            oracle_acc = val_tgt_acc
            oracle_epoch = epoch

        record = {
            "epoch": epoch,
            "train_loss": mean_cls_loss,
            "train_loss_cls": mean_cls_loss,
            "train_loss_dom": mean_dom_loss,
            "val_source_acc": val_src_acc,
            "val_target_entropy": val_tgt_entropy,
            "val_target_acc_oracle_track": val_tgt_acc,
        }
        history_records.append(record)

    # Save complete training trajectory
    pd.DataFrame(history_records).to_csv(history_path, index=False)

    # Restore theta* = argmin_theta H(theta) and audit source-domain geometry
    model.load_state_dict(best_state_dict)
    Z_s, y_s, src_final = extract_features_and_evaluate(model, src_eval_loader, device)
    Z_t, _, tgt_final = extract_features_and_evaluate(model, tgt_eval_loader, device)

    geom_src = compute_ffi(Z_s, y_s, d=Z_s.shape[1])
    centroid_gap = float(np.linalg.norm(np.mean(Z_s, axis=0) - np.mean(Z_t, axis=0)))

    return {
        "Selected_Epoch": int(best_epoch),
        "Oracle_Epoch": int(oracle_epoch),
        "Source_Acc": float(src_final["accuracy"]),
        "Target_Acc": float(tgt_final["accuracy"]),
        "Oracle_Acc": float(oracle_acc),
        "Oracle_Gap": float(oracle_acc - tgt_final["accuracy"]),
        "Target_Entropy": float(tgt_final["entropy"]),
        "Src_FFI": float(geom_src["ffi"]),
        "Src_Erank": float(geom_src["erank"]),
        "Src_DR": float(geom_src["dr"]),
        "Src_Erank_Norm": float(geom_src["erank_norm"]),
        "Src_DR_Norm": float(geom_src["dr_norm"]),
        "Centroid_Gap": centroid_gap,
    }
