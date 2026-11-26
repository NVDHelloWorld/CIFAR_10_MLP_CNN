"""Run all Q2 experiments: Q2(a) reuse & summary, Q2(b) spatial permutation, Q2(c) grayscale + error/confidence analysis."""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from pathlib import Path
import numpy as np
import torch

from data_utils import SEED, CIFAR10_CLASSES, prepare_datasets, make_loaders
from models import MLPReg, CNNMatched, count_parameters
from train_utils import train_model, evaluate_loader

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def analyze_predictions(probs: np.ndarray, targets: np.ndarray):
    preds = probs.argmax(axis=1)
    conf = probs.max(axis=1)
    correct = preds == targets

    acc = float(correct.mean())
    mean_conf_all = float(conf.mean())
    mean_conf_correct = float(conf[correct].mean()) if correct.any() else 0.0
    mean_conf_wrong = float(conf[~correct].mean()) if (~correct).any() else 0.0
    high_conf_err_of_errors = float((conf[~correct] >= 0.80).mean()) if (~correct).any() else 0.0
    high_conf_err_of_all = float((~correct & (conf >= 0.80)).mean())

    # Expected Calibration Error (10 bins)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for i in range(10):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += (mask.sum() / len(conf)) * abs(correct[mask].mean() - conf[mask].mean())

    # Per-class accuracy
    per_class_acc = {}
    for idx, cls_name in enumerate(CIFAR10_CLASSES):
        m = targets == idx
        per_class_acc[cls_name] = float((preds[m] == targets[m]).mean())

    # Confusion matrix (10x10)
    cm = np.zeros((10, 10), dtype=int)
    for t, p in zip(targets, preds):
        cm[t, p] += 1

    # Top confused off-diagonal pairs
    pairs = []
    for i in range(10):
        for j in range(10):
            if i != j:
                pairs.append((int(cm[i, j]), CIFAR10_CLASSES[i], CIFAR10_CLASSES[j]))
    pairs.sort(reverse=True)

    return {
        "accuracy": acc,
        "mean_conf_all": mean_conf_all,
        "mean_conf_correct": mean_conf_correct,
        "mean_conf_wrong": mean_conf_wrong,
        "high_conf_err_rate_among_errors": high_conf_err_of_errors,
        "high_conf_err_rate_overall": high_conf_err_of_all,
        "ece": float(ece),
        "per_class_acc": per_class_acc,
        "confusion_matrix": cm.tolist(),
        "top_confusions": [
            {"count": c, "true": t, "pred": p} for c, t, p in pairs[:8]
        ],
    }


def run_condition(condition: str, epochs: int = 12, batch_size: int = 128):
    device = torch.device("cpu")
    print(f"\n=== Preparing {condition.upper()} CIFAR-10 (Seed={SEED}) ===", flush=True)
    train_ds, val_ds, test_ds, _ = prepare_datasets(DATA_DIR, condition=condition, seed=SEED)
    train_loader, val_loader, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size=batch_size, seed=SEED)

    models = {
        "MLP-Reg": MLPReg(hidden=32, dropout=0.2),
        "CNN-Matched": CNNMatched(dropout=0.2),
    }

    cond_results = {}
    for name, model in models.items():
        cache_file = RESULTS_DIR / f"q2_{condition}_{name}.json"
        if cache_file.exists():
            print(f"\n--- Skipping {name}-{condition} (loaded from {cache_file.name}) ---", flush=True)
            with open(cache_file, "r") as f:
                cond_results[name] = json.load(f)
            continue

        n_params = count_parameters(model)
        print(f"\n--- Training {name} on {condition} ({n_params:,} params) ---", flush=True)
        model, hist, best_val_acc, best_epoch = train_model(
            model,
            train_loader,
            val_loader,
            epochs=epochs,
            lr=2e-3,
            weight_decay=1e-4,
            seed=SEED,
            device=device,
            name=f"{name}-{condition}",
        )
        test_loss, test_acc, probs, targets = evaluate_loader(model, test_loader, device, return_details=True)
        print(
            f"[{name}-{condition}] Best Val Acc: {best_val_acc*100:.2f}% (ep {best_epoch}) | "
            f"Test Acc: {test_acc*100:.2f}% | Test Loss: {test_loss:.4f}",
            flush=True,
        )
        np.savez(RESULTS_DIR / f"{name}_{condition}_test_preds.npz", probs=probs, targets=targets)

        res = {
            "params": n_params,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "test_acc": test_acc,
            "test_loss": test_loss,
            "history": hist,
            "analysis": analyze_predictions(probs, targets),
        }
        cond_results[name] = res
        with open(cache_file, "w") as f:
            json.dump(res, f, indent=2)
    return cond_results


def main():
    torch.set_num_threads(4)

    # Load Q1(a) clean results for MLP-Reg and CNN-Matched (reused in Q2(a))
    with open(RESULTS_DIR / "q1_results.json", "r") as f:
        q1_data = json.load(f)

    clean_results = {}
    for name in ("MLP-Reg", "CNN-Matched"):
        npz = np.load(RESULTS_DIR / f"{name}_clean_test_preds.npz")
        entry = dict(q1_data["q1a"][name])
        entry["analysis"] = analyze_predictions(npz["probs"], npz["targets"])
        clean_results[name] = entry

    permuted_results = run_condition("permuted", epochs=12, batch_size=128)
    grayscale_results = run_condition("grayscale", epochs=12, batch_size=128)

    out = {
        "seed": SEED,
        "clean_reused_from_q1a": clean_results,
        "permuted_q2b": permuted_results,
        "grayscale_q2c": grayscale_results,
    }
    with open(RESULTS_DIR / "q2_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/q2_results.json", flush=True)


if __name__ == "__main__":
    main()
