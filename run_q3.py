"""Run all Q3 experiments (resumable per model):
Q3(a): 3 ConvAutoencoders (latent_dim = 16, 64, 256)
Q3(b): Denoising Autoencoder (Gaussian noise sigma=0.25) + Fixed CNN-Matched evaluation
Q3(c): Linear probing on frozen representations vs reconstruction quality
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

from data_utils import SEED, load_cifar10_raw, get_stratified_split
from models import CNNMatched, count_parameters
from q3_models import ConvAutoencoder
from train_utils import set_seed

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def get_pixel01_splits():
    """Return [0,1] float32 NCHW arrays and labels, and save split indices."""
    x_tv, y_tv, x_test, y_test = load_cifar10_raw(DATA_DIR)
    x_train, y_train, x_val, y_val, train_idx, val_idx = get_stratified_split(x_tv, y_tv, seed=SEED)

    split_file = RESULTS_DIR / f"split_seed{SEED}.npz"
    if not split_file.exists():
        np.savez(split_file, train_idx=train_idx, val_idx=val_idx, seed=SEED)

    x_tr = x_train.astype(np.float32) / 255.0
    x_va = x_val.astype(np.float32) / 255.0
    x_te = x_test.astype(np.float32) / 255.0
    return x_tr, y_train, x_va, y_val, x_te, y_test


def add_gaussian_noise(x: np.ndarray, sigma: float = 0.25, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.normal(0.0, sigma, size=x.shape).astype(np.float32)
    return np.clip(x + noise, 0.0, 1.0)


@torch.no_grad()
def eval_ae(model: ConvAutoencoder, x_in: np.ndarray, x_target: np.ndarray, device: torch.device):
    model.eval()
    ds = TensorDataset(torch.from_numpy(x_in), torch.from_numpy(x_target))
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    total_mse = 0.0
    total_n = 0
    recons = []
    latents = []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        recon, z = model(xb)
        # Mean squared error per image (averaged over C*H*W)
        mse = F.mse_loss(recon, yb, reduction="none").mean(dim=(1, 2, 3))
        total_mse += mse.sum().item()
        total_n += xb.size(0)
        recons.append(recon.cpu().numpy())
        latents.append(z.cpu().numpy())
    avg_mse = total_mse / total_n
    psnr = float(10.0 * np.log10(1.0 / max(avg_mse, 1e-12)))
    return avg_mse, psnr, np.concatenate(recons, axis=0), np.concatenate(latents, axis=0)


def train_ae(
    latent_dim: int,
    x_in_tr: np.ndarray,
    x_tgt_tr: np.ndarray,
    x_in_va: np.ndarray,
    x_tgt_va: np.ndarray,
    epochs: int = 12,
    lr: float = 2e-3,
    batch_size: int = 128,
    device: torch.device = torch.device("cpu"),
    name: str = "AE",
):
    set_seed(SEED)
    model = ConvAutoencoder(latent_dim=latent_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_ds = TensorDataset(torch.from_numpy(x_in_tr), torch.from_numpy(x_tgt_tr))
    g = torch.Generator()
    g.manual_seed(SEED)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g)

    history = {"train_mse": [], "val_mse": []}
    best_val_mse = float("inf")
    best_epoch = -1
    best_state = None
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_mse_sum = 0.0
        tr_n = 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            recon, _ = model(xb)
            loss = F.mse_loss(recon, yb)
            loss.backward()
            optimizer.step()
            tr_mse_sum += loss.item() * xb.size(0)
            tr_n += xb.size(0)

        scheduler.step()
        tr_mse = tr_mse_sum / tr_n
        va_mse, va_psnr, _, _ = eval_ae(model, x_in_va, x_tgt_va, device)
        history["train_mse"].append(tr_mse)
        history["val_mse"].append(va_mse)

        if va_mse < best_val_mse:
            best_val_mse = va_mse
            best_epoch = epoch
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 3 == 0 or epoch == epochs:
            print(
                f"[{name}] Ep {epoch:02d}/{epochs} | Train MSE: {tr_mse:.5f} | "
                f"Val MSE: {va_mse:.5f} (PSNR {va_psnr:.2f} dB) | {time.time()-t0:.1f}s",
                flush=True,
            )

    model.load_state_dict(best_state)
    return model, history, best_val_mse, best_epoch


@torch.no_grad()
def classify_with_fixed_cnn(cnn: nn.Module, x_01: np.ndarray, y: np.ndarray, mean: np.ndarray, std: np.ndarray, device: torch.device):
    """Normalize [0,1] images using clean train (mean, std) and evaluate frozen CNN-Matched."""
    cnn.eval()
    x_norm = (x_01 - mean) / std
    ds = TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y))
    loader = DataLoader(ds, batch_size=256, shuffle=False)
    correct = 0
    total = 0
    total_loss = 0.0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = cnn(xb)
        total_loss += F.cross_entropy(logits, yb, reduction="sum").item()
        correct += (logits.argmax(dim=1) == yb).sum().item()
        total += yb.size(0)
    return correct / total, total_loss / total


def train_linear_probe(z_tr: np.ndarray, y_tr: np.ndarray, z_va: np.ndarray, y_va: np.ndarray, z_te: np.ndarray, y_te: np.ndarray, device: torch.device):
    """Standardize frozen latents using train stats and fit a linear classifier."""
    mu = z_tr.mean(axis=0, keepdims=True)
    sd = z_tr.std(axis=0, keepdims=True) + 1e-6
    z_tr_s = ((z_tr - mu) / sd).astype(np.float32)
    z_va_s = ((z_va - mu) / sd).astype(np.float32)
    z_te_s = ((z_te - mu) / sd).astype(np.float32)

    set_seed(SEED)
    probe = nn.Linear(z_tr.shape[1], 10).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-2, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)

    tr_ds = TensorDataset(torch.from_numpy(z_tr_s), torch.from_numpy(y_tr))
    g = torch.Generator()
    g.manual_seed(SEED)
    tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=True, generator=g)

    best_va_acc = -1.0
    best_state = None
    for ep in range(30):
        probe.train()
        for zb, yb in tr_loader:
            zb, yb = zb.to(device), yb.to(device)
            opt.zero_grad()
            loss = F.cross_entropy(probe(zb), yb)
            loss.backward()
            opt.step()
        sched.step()
        probe.eval()
        with torch.no_grad():
            va_acc = (probe(torch.from_numpy(z_va_s).to(device)).argmax(1).cpu().numpy() == y_va).mean()
        if va_acc > best_va_acc:
            best_va_acc = float(va_acc)
            best_state = {k: v.cpu().clone() for k, v in probe.state_dict().items()}

    probe.load_state_dict(best_state)
    probe.eval()
    with torch.no_grad():
        te_acc = float((probe(torch.from_numpy(z_te_s).to(device)).argmax(1).cpu().numpy() == y_te).mean())
    return best_va_acc, te_acc


def main():
    torch.set_num_threads(4)
    device = torch.device("cpu")
    x_tr, y_tr, x_va, y_va, x_te, y_te = get_pixel01_splits()

    mean = x_tr.mean(axis=(0, 2, 3), keepdims=True)
    std = x_tr.std(axis=(0, 2, 3), keepdims=True) + 1e-7

    # Q3(a): Three ConvAutoencoders differing only in bottleneck size
    bottlenecks = [16, 64, 256]
    q3a_results = {}
    latents_cache = {}

    for d in bottlenecks:
        name = f"AE-{d}"
        cache_json = RESULTS_DIR / f"q3a_{name}.json"
        ckpt_path = RESULTS_DIR / f"{name}.pt"
        lat_path = RESULTS_DIR / f"{name}_latents.npz"

        if cache_json.exists() and ckpt_path.exists() and lat_path.exists():
            print(f"--- Skipping {name} (loaded from cache) ---", flush=True)
            with open(cache_json, "r") as f:
                q3a_results[name] = json.load(f)
            npz = np.load(lat_path)
            latents_cache[name] = (npz["z_tr"], npz["z_va"], npz["z_te"])
            continue

        model = ConvAutoencoder(latent_dim=d)
        n_params = count_parameters(model)
        print(f"\n--- Training {name} (bottleneck={d}, params={n_params:,}) ---", flush=True)
        model, hist, best_val_mse, best_ep = train_ae(
            d, x_tr, x_tr, x_va, x_va, epochs=12, lr=2e-3, device=device, name=name
        )
        va_mse, va_psnr, _, z_va = eval_ae(model, x_va, x_va, device)
        te_mse, te_psnr, _, z_te = eval_ae(model, x_te, x_te, device)
        _, _, _, z_tr = eval_ae(model, x_tr, x_tr, device)

        torch.save(model.state_dict(), ckpt_path)
        np.savez(lat_path, z_tr=z_tr, z_va=z_va, z_te=z_te)
        latents_cache[name] = (z_tr, z_va, z_te)

        res = {
            "bottleneck": d,
            "params": n_params,
            "best_epoch": best_ep,
            "val_mse": va_mse,
            "val_psnr": va_psnr,
            "test_mse": te_mse,
            "test_psnr": te_psnr,
            "history": hist,
        }
        q3a_results[name] = res
        with open(cache_json, "w") as f:
            json.dump(res, f, indent=2)

    # Select best clean AE by validation MSE
    selected_ae_name = min(q3a_results.keys(), key=lambda k: q3a_results[k]["val_mse"])
    selected_dim = q3a_results[selected_ae_name]["bottleneck"]
    print(f"\n[Q3a] Selected Clean AE by Val MSE: {selected_ae_name} (Val MSE={q3a_results[selected_ae_name]['val_mse']:.5f}, Test MSE={q3a_results[selected_ae_name]['test_mse']:.5f})", flush=True)

    # Q3(b): Denoising Autoencoder (Gaussian noise sigma=0.25)
    sigma = 0.25
    x_tr_noisy = add_gaussian_noise(x_tr, sigma=sigma, seed=SEED + 301)
    x_va_noisy = add_gaussian_noise(x_va, sigma=sigma, seed=SEED + 302)
    x_te_noisy = add_gaussian_noise(x_te, sigma=sigma, seed=SEED + 303)

    dae_name = f"DAE-{selected_dim}"
    dae_json = RESULTS_DIR / f"q3b_{dae_name}.json"
    dae_ckpt = RESULTS_DIR / f"{dae_name}.pt"
    dae_lat_path = RESULTS_DIR / f"{dae_name}_latents.npz"

    if dae_json.exists() and dae_ckpt.exists() and dae_lat_path.exists():
        print(f"--- Skipping {dae_name} (loaded from cache) ---", flush=True)
        with open(dae_json, "r") as f:
            q3b_results = json.load(f)
        npz = np.load(dae_lat_path)
        latents_cache[dae_name] = (npz["z_tr"], npz["z_va"], npz["z_te"])
    else:
        print(f"\n--- Training {dae_name} (Gaussian noise sigma={sigma}) ---", flush=True)
        dae_model, dae_hist, dae_best_va, dae_best_ep = train_ae(
            selected_dim, x_tr_noisy, x_tr, x_va_noisy, x_va, epochs=12, lr=2e-3, device=device, name=dae_name
        )
        torch.save(dae_model.state_dict(), dae_ckpt)

        # Load clean AE-256 baseline for comparison
        clean_ae = ConvAutoencoder(latent_dim=selected_dim).to(device)
        clean_ae.load_state_dict(torch.load(RESULTS_DIR / f"{selected_ae_name}.pt", map_location=device))

        # Reconstructions of noisy test images
        noisy_input_mse = float(np.mean((x_te_noisy - x_te) ** 2))
        clean_ae_mse, clean_ae_psnr, recon_clean_ae_te, _ = eval_ae(clean_ae, x_te_noisy, x_te, device)
        dae_mse, dae_psnr, recon_dae_te, z_te_dae_noisy = eval_ae(dae_model, x_te_noisy, x_te, device)
        _, _, _, z_tr_dae_clean = eval_ae(dae_model, x_tr, x_tr, device)
        _, _, _, z_va_dae_clean = eval_ae(dae_model, x_va, x_va, device)
        _, _, _, z_te_dae_clean = eval_ae(dae_model, x_te, x_te, device)
        np.savez(dae_lat_path, z_tr=z_tr_dae_clean, z_va=z_va_dae_clean, z_te=z_te_dae_clean)
        latents_cache[dae_name] = (z_tr_dae_clean, z_va_dae_clean, z_te_dae_clean)

        # Save a few sample images for visual figure
        np.savez(
            RESULTS_DIR / "q3b_samples.npz",
            clean=x_te[:8],
            noisy=x_te_noisy[:8],
            recon_clean_ae=recon_clean_ae_te[:8],
            recon_dae=recon_dae_te[:8],
        )

        # Fixed CNN-Matched classifier from Q1(a)
        cnn = CNNMatched(dropout=0.2).to(device)
        cnn.load_state_dict(torch.load(RESULTS_DIR / "CNN-Matched_clean.pt", map_location=device))

        acc_clean, loss_clean = classify_with_fixed_cnn(cnn, x_te, y_te, mean, std, device)
        acc_noisy, loss_noisy = classify_with_fixed_cnn(cnn, x_te_noisy, y_te, mean, std, device)
        acc_recon_clean_ae, loss_recon_clean_ae = classify_with_fixed_cnn(cnn, recon_clean_ae_te, y_te, mean, std, device)
        acc_recon_dae, loss_recon_dae = classify_with_fixed_cnn(cnn, recon_dae_te, y_te, mean, std, device)

        q3b_results = {
            "sigma": sigma,
            "selected_ae": selected_ae_name,
            "dae_params": count_parameters(dae_model),
            "dae_best_epoch": dae_best_ep,
            "dae_best_val_mse": dae_best_va,
            "history": dae_hist,
            "test_recon_mse": {
                "noisy_input": noisy_input_mse,
                "clean_ae_on_noisy": clean_ae_mse,
                "dae_on_noisy": dae_mse,
            },
            "test_recon_psnr": {
                "clean_ae_on_noisy": clean_ae_psnr,
                "dae_on_noisy": dae_psnr,
            },
            "fixed_cnn_test_acc": {
                "clean_images": acc_clean,
                "noisy_images": acc_noisy,
                "clean_ae_recons": acc_recon_clean_ae,
                "dae_recons": acc_recon_dae,
            },
            "fixed_cnn_test_loss": {
                "clean_images": loss_clean,
                "noisy_images": loss_noisy,
                "clean_ae_recons": loss_recon_clean_ae,
                "dae_recons": loss_recon_dae,
            },
        }
        with open(dae_json, "w") as f:
            json.dump(q3b_results, f, indent=2)

    print("\n=== Q3(c): Linear Probing on Frozen Representations ===", flush=True)
    q3c_results = {}
    for rep_name in ["AE-16", "AE-64", "AE-256", dae_name]:
        z_tr, z_va, z_te = latents_cache[rep_name]
        va_acc, te_acc = train_linear_probe(z_tr, y_tr, z_va, y_va, z_te, y_te, device)
        if rep_name in q3a_results:
            te_mse = q3a_results[rep_name]["test_mse"]
            te_psnr = q3a_results[rep_name]["test_psnr"]
        else:
            # DAE evaluated on clean images
            dae_m = ConvAutoencoder(latent_dim=selected_dim).to(device)
            dae_m.load_state_dict(torch.load(dae_ckpt, map_location=device))
            te_mse, te_psnr, _, _ = eval_ae(dae_m, x_te, x_te, device)

        print(
            f"[Probe {rep_name}] Val Acc: {va_acc*100:.2f}% | Test Acc: {te_acc*100:.2f}% | "
            f"Clean Test MSE: {te_mse:.5f} (PSNR {te_psnr:.2f} dB)",
            flush=True,
        )
        q3c_results[rep_name] = {
            "dim": int(z_tr.shape[1]),
            "probe_val_acc": va_acc,
            "probe_test_acc": te_acc,
            "clean_test_mse": te_mse,
            "clean_test_psnr": te_psnr,
        }

    out = {
        "seed": SEED,
        "q3a": q3a_results,
        "selected_clean_ae": selected_ae_name,
        "q3b": q3b_results,
        "q3c": q3c_results,
    }
    with open(RESULTS_DIR / "q3_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/q3_results.json", flush=True)


if __name__ == "__main__":
    main()
