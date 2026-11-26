"""Training, checkpointing (by validation accuracy), and evaluation utilities."""

import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: torch.device, return_details: bool = False):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_n = 0
    all_probs = []
    all_targets = []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y, reduction="sum")
        total_loss += loss.item()
        probs = F.softmax(logits, dim=1)
        preds = probs.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_n += y.size(0)
        if return_details:
            all_probs.append(probs.cpu().numpy())
            all_targets.append(y.cpu().numpy())

    avg_loss = total_loss / total_n
    acc = total_correct / total_n
    if not return_details:
        return avg_loss, acc

    probs_np = np.concatenate(all_probs, axis=0)
    targets_np = np.concatenate(all_targets, axis=0)
    return avg_loss, acc, probs_np, targets_np


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 25,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 26005,
    device: torch.device = torch.device("cpu"),
    name: str = "Model",
):
    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_state = None
    best_epoch = -1

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

            tr_loss += loss.item() * y.size(0)
            tr_correct += (logits.argmax(dim=1) == y).sum().item()
            tr_n += y.size(0)

        scheduler.step()
        tr_loss /= tr_n
        tr_acc = tr_correct / tr_n
        va_loss, va_acc = evaluate_loader(model, val_loader, device)

        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["val_loss"].append(va_loss)
        history["val_acc"].append(va_acc)

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.time() - t0
            print(
                f"[{name}] Epoch {epoch:02d}/{epochs} | "
                f"Train Loss: {tr_loss:.4f} Acc: {tr_acc*100:.2f}% | "
                f"Val Loss: {va_loss:.4f} Acc: {va_acc*100:.2f}% | "
                f"Elapsed: {elapsed:.1f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    return model, history, best_val_acc, best_epoch


def train_memorization(
    model: nn.Module,
    train_ds,
    val_loader: DataLoader,
    is_noisy: torch.Tensor,
    y_train_clean: torch.Tensor,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 128,
    seed: int = 26005,
    device: torch.device = torch.device("cpu"),
):
    """
    Train high-capacity MLP on 40% label-corrupted CIFAR-10 and track:
    - clean_train_acc / loss (60% uncorrupted training subset)
    - noisy_train_acc / loss (40% corrupted training subset vs corrupted label)
    - noisy_train_true_acc (40% corrupted subset vs original true label!)
    - val_acc / loss (clean 5,000 validation set)
    - weight_l2 (total L2 norm of parameters)
    """
    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, generator=g)

    # Full-dataset eval loader for clean vs noisy train subsets
    eval_train_loader = DataLoader(train_ds, batch_size=512, shuffle=False)
    is_noisy_np = is_noisy.numpy()
    y_clean_np = y_train_clean.numpy()

    history = {
        "clean_train_acc": [],
        "clean_train_loss": [],
        "noisy_train_acc": [],
        "noisy_train_loss": [],
        "noisy_train_true_acc": [],
        "val_acc": [],
        "val_loss": [],
        "weight_l2": [],
    }

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()

        # Evaluate clean vs noisy training subsets cleanly
        model.eval()
        all_preds = []
        all_losses = []
        all_targets = []
        with torch.no_grad():
            for x, y in eval_train_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                losses = F.cross_entropy(logits, y, reduction="none")
                all_preds.append(logits.argmax(dim=1).cpu().numpy())
                all_losses.append(losses.cpu().numpy())
                all_targets.append(y.cpu().numpy())

        preds_np = np.concatenate(all_preds)
        losses_np = np.concatenate(all_losses)
        targets_np = np.concatenate(all_targets)

        clean_mask = ~is_noisy_np
        clean_acc = float((preds_np[clean_mask] == targets_np[clean_mask]).mean())
        clean_loss = float(losses_np[clean_mask].mean())

        noisy_acc = float((preds_np[is_noisy_np] == targets_np[is_noisy_np]).mean())
        noisy_loss = float(losses_np[is_noisy_np].mean())
        noisy_true_acc = float((preds_np[is_noisy_np] == y_clean_np[is_noisy_np]).mean())

        va_loss, va_acc = evaluate_loader(model, val_loader, device)
        w_l2 = float(
            np.sqrt(sum(p.detach().cpu().pow(2).sum().item() for p in model.parameters()))
        )

        history["clean_train_acc"].append(clean_acc)
        history["clean_train_loss"].append(clean_loss)
        history["noisy_train_acc"].append(noisy_acc)
        history["noisy_train_loss"].append(noisy_loss)
        history["noisy_train_true_acc"].append(noisy_true_acc)
        history["val_acc"].append(va_acc)
        history["val_loss"].append(va_loss)
        history["weight_l2"].append(w_l2)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            elapsed = time.time() - t0
            print(
                f"[Mem] Ep {epoch:02d}/{epochs} | "
                f"CleanTr: {clean_acc*100:.1f}% | "
                f"NoisyTr(corrupt): {noisy_acc*100:.1f}% | "
                f"NoisyTr(true): {noisy_true_acc*100:.1f}% | "
                f"Val: {va_acc*100:.1f}% | L2: {w_l2:.1f} | {elapsed:.1f}s",
                flush=True,
            )

    return model, history
