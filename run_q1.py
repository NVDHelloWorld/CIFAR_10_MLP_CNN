"""Run all Q1 experiments (resumable per model): Q1(a) MLP vs CNN, Q1(b) Memorization trajectory."""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from pathlib import Path
import numpy as np
import torch

from data_utils import SEED, prepare_datasets, make_loaders
from models import (
    MLPBaseline,
    MLPReg,
    MLPWideShallow,
    CNNMatched,
    MLPHighCap,
    count_parameters,
)
from train_utils import train_model, train_memorization, evaluate_loader

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def main():
    torch.set_num_threads(4)
    device = torch.device("cpu")
    epochs_a = 12
    batch_size = 128

    print("=== Preparing Clean CIFAR-10 (Seed=26005, 45k/5k/10k) ===", flush=True)
    train_ds, val_ds, test_ds, _ = prepare_datasets(DATA_DIR, condition="clean", seed=SEED)
    train_loader, val_loader, test_loader = make_loaders(train_ds, val_ds, test_ds, batch_size=batch_size, seed=SEED)

    models_q1a = {
        "MLP-Baseline": MLPBaseline(hidden=32),
        "MLP-Reg": MLPReg(hidden=32, dropout=0.2),
        "MLP-WideShallow": MLPWideShallow(hidden=33, dropout=0.2),
        "CNN-Matched": CNNMatched(dropout=0.2),
    }

    q1a_results = {}
    for name, model in models_q1a.items():
        cache_file = RESULTS_DIR / f"q1a_{name}.json"
        if cache_file.exists():
            print(f"\n--- Skipping {name} (loaded from {cache_file.name}) ---", flush=True)
            with open(cache_file, "r") as f:
                q1a_results[name] = json.load(f)
            continue

        n_params = count_parameters(model)
        print(f"\n--- Training {name} ({n_params:,} params) ---", flush=True)
        model, hist, best_val_acc, best_epoch = train_model(
            model,
            train_loader,
            val_loader,
            epochs=epochs_a,
            lr=2e-3,
            weight_decay=1e-4,
            seed=SEED,
            device=device,
            name=name,
        )
        test_loss, test_acc, probs, targets = evaluate_loader(model, test_loader, device, return_details=True)
        print(
            f"[{name}] Best Val Acc: {best_val_acc*100:.2f}% (epoch {best_epoch}) | "
            f"Final Test Acc: {test_acc*100:.2f}% | Test Loss: {test_loss:.4f}",
            flush=True,
        )

        torch.save(model.state_dict(), RESULTS_DIR / f"{name}_clean.pt")
        if name in ("MLP-Reg", "CNN-Matched"):
            np.savez(RESULTS_DIR / f"{name}_clean_test_preds.npz", probs=probs, targets=targets)

        res = {
            "params": n_params,
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
            "test_acc": test_acc,
            "test_loss": test_loss,
            "history": hist,
        }
        q1a_results[name] = res
        with open(cache_file, "w") as f:
            json.dump(res, f, indent=2)

    q1b_cache = RESULTS_DIR / "q1b_mem.json"
    if q1b_cache.exists():
        print(f"\n--- Skipping Q1(b) (loaded from {q1b_cache.name}) ---", flush=True)
        with open(q1b_cache, "r") as f:
            q1b_res = json.load(f)
    else:
        print("\n=== Q1(b): Memorization vs Structure Learning (40% Corrupted Labels) ===", flush=True)
        train_ds_n, val_ds_n, test_ds_n, extra_n = prepare_datasets(
            DATA_DIR, condition="clean", seed=SEED, noise_rate=0.40
        )
        _, val_loader_n, test_loader_n = make_loaders(train_ds_n, val_ds_n, test_ds_n, batch_size=batch_size, seed=SEED)

        mem_model = MLPHighCap(hidden=512)
        mem_params = count_parameters(mem_model)
        print(f"--- Training MLP-HighCap ({mem_params:,} params) for 40 epochs ---", flush=True)
        mem_model, mem_hist = train_memorization(
            mem_model,
            train_ds_n,
            val_loader_n,
            is_noisy=extra_n["is_noisy"],
            y_train_clean=extra_n["y_train_clean"],
            epochs=40,
            lr=1e-3,
            batch_size=batch_size,
            seed=SEED,
            device=device,
        )
        mem_test_loss, mem_test_acc = evaluate_loader(mem_model, test_loader_n, device)
        print(f"[MLP-HighCap] Final Test Acc: {mem_test_acc*100:.2f}% | Test Loss: {mem_test_loss:.4f}", flush=True)
        q1b_res = {
            "params": mem_params,
            "noise_rate": 0.40,
            "epochs": 40,
            "final_test_acc": mem_test_acc,
            "final_test_loss": mem_test_loss,
            "history": mem_hist,
        }
        with open(q1b_cache, "w") as f:
            json.dump(q1b_res, f, indent=2)

    out = {
        "seed": SEED,
        "q1a": q1a_results,
        "q1b": q1b_res,
    }
    with open(RESULTS_DIR / "q1_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/q1_results.json", flush=True)


if __name__ == "__main__":
    main()
