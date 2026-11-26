"""Run all Q4 (Bonus) experiments on the fixed AE-256 representation:
Q4(a): 5x3 C & Kernel SVM sweep on fixed stratified 10k training subset
Q4(b): Difficult class pairs, support vectors, and near-boundary test examples
Q4(c): Unsupervised clustering (KMeans / GMM) vs SVM classification on test set
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
import time
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    silhouette_score,
    adjusted_rand_score,
    normalized_mutual_info_score,
)

from data_utils import SEED, CIFAR10_CLASSES, load_cifar10_raw, get_stratified_split

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def ovo_pair_index(i: int, j: int, n_classes: int = 10) -> int:
    """Return column index in sklearn SVC(decision_function_shape='ovo') for pair (i < j)."""
    assert i < j
    idx = 0
    for a in range(i):
        idx += (n_classes - 1 - a)
    idx += (j - i - 1)
    return idx


def main():
    t0 = time.time()
    print("=== Loading AE-256 Fixed Representation & CIFAR-10 Images ===", flush=True)
    lat = np.load(RESULTS_DIR / "AE-256_latents.npz")
    z_tr_full, z_va, z_te = lat["z_tr"], lat["z_va"], lat["z_te"]

    x_tv, y_tv, x_test, y_test = load_cifar10_raw(DATA_DIR)
    x_train_full, y_train_full, x_val, y_val, _, _ = get_stratified_split(x_tv, y_tv, seed=SEED)

    # Fixed stratified 5,000-sample training subset (chosen BEFORE model selection)
    sss = StratifiedShuffleSplit(n_splits=1, train_size=5000, random_state=SEED)
    sub_idx, _ = next(sss.split(np.zeros(len(y_train_full)), y_train_full))
    np.savez(RESULTS_DIR / f"q4_subset_seed{SEED}.npz", sub_idx=sub_idx)

    z_tr = z_tr_full[sub_idx]
    y_tr = y_train_full[sub_idx]
    x_tr_img = x_train_full[sub_idx]

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(z_tr)
    X_va = scaler.transform(z_va)
    X_te = scaler.transform(z_te)

    # Q4(a): C and Kernel Sweep
    C_values = [0.01, 0.1, 1.0, 10.0, 100.0]
    kernels = ["linear", "rbf", "poly"]

    sweep_cache = RESULTS_DIR / "q4a_sweep.json"
    if sweep_cache.exists():
        print("--- Loading Q4(a) sweep from cache ---", flush=True)
        with open(sweep_cache, "r") as f:
            q4a_data = json.load(f)
        sweep_results = q4a_data["sweep"]
    else:
        print("\n=== Q4(a): SVM C & Kernel Sweep (5k train / 5k val) ===", flush=True)
        sweep_results = []
        for kernel in kernels:
            for C in C_values:
                pt_cache = RESULTS_DIR / f"q4a_{kernel}_{C}.json"
                if pt_cache.exists():
                    with open(pt_cache, "r") as f:
                        row = json.load(f)
                    sweep_results.append(row)
                    print(f"[SVM {kernel:6s} C={C:6.2f}] (cached) Val: {row['val_acc']*100:.2f}%", flush=True)
                    continue
                t_fit = time.time()
                svc = SVC(
                    C=C,
                    kernel=kernel,
                    degree=3,
                    gamma="scale",
                    max_iter=3000,
                    cache_size=1000,
                    decision_function_shape="ovo",
                    random_state=SEED,
                )
                svc.fit(X_tr, y_tr)
                tr_acc = float(accuracy_score(y_tr, svc.predict(X_tr)))
                va_acc = float(accuracy_score(y_val, svc.predict(X_va)))
                sv_frac = float(len(svc.support_) / len(X_tr))
                print(
                    f"[SVM {kernel:6s} C={C:6.2f}] Train: {tr_acc*100:.2f}% | "
                    f"Val: {va_acc*100:.2f}% | SV frac: {sv_frac*100:.1f}% | {time.time()-t_fit:.1f}s",
                    flush=True,
                )
                row = {
                    "kernel": kernel,
                    "C": C,
                    "train_acc": tr_acc,
                    "val_acc": va_acc,
                    "sv_fraction": sv_frac,
                    "n_sv": int(len(svc.support_)),
                }
                sweep_results.append(row)
                with open(pt_cache, "w") as f:
                    json.dump(row, f, indent=2)
        with open(sweep_cache, "w") as f:
            json.dump({"sweep": sweep_results}, f, indent=2)

    best_cfg = max(sweep_results, key=lambda r: r["val_acc"])
    print(f"\n[Q4a] Selected by Val Acc: kernel={best_cfg['kernel']}, C={best_cfg['C']} (Val={best_cfg['val_acc']*100:.2f}%)", flush=True)

    # Fit selected SVM once and evaluate on official test set
    best_svc = SVC(
        C=best_cfg["C"],
        kernel=best_cfg["kernel"],
        degree=3,
        gamma="scale",
        cache_size=1000,
        decision_function_shape="ovo",
        random_state=SEED,
    )
    best_svc.fit(X_tr, y_tr)
    te_preds = best_svc.predict(X_te)
    te_acc = float(accuracy_score(y_test, te_preds))
    cm = confusion_matrix(y_test, te_preds)
    per_class_svm = {
        CIFAR10_CLASSES[i]: float(cm[i, i] / cm[i].sum()) for i in range(10)
    }
    print(f"[Q4a] Selected SVM Official Test Acc: {te_acc*100:.2f}%", flush=True)

    # Q4(b): Top 3 difficult class pairs, support vectors & near-boundary test examples
    print("\n=== Q4(b): Difficult Class Pairs & Boundary Geometry ===", flush=True)
    pair_errors = []
    for i in range(10):
        for j in range(i + 1, 10):
            err_ij = int(cm[i, j] + cm[j, i])
            pair_errors.append((err_ij, i, j))
    pair_errors.sort(reverse=True)
    top3_pairs = pair_errors[:3]

    ovo_scores_te = best_svc.decision_function(X_te)  # shape (10000, 45)
    ovo_scores_tr = best_svc.decision_function(X_tr)  # shape (10000, 45)
    sv_mask = np.zeros(len(X_tr), dtype=bool)
    sv_mask[best_svc.support_] = True

    q4b_pairs = []
    saved_imgs = {}

    for rank, (err_cnt, i, j) in enumerate(top3_pairs):
        col = ovo_pair_index(i, j, 10)
        name_i, name_j = CIFAR10_CLASSES[i], CIFAR10_CLASSES[j]
        pair_label = f"{name_i}_vs_{name_j}"

        # Test examples belonging to class i or j
        te_mask = (y_test == i) | (y_test == j)
        te_indices = np.where(te_mask)[0]
        scores_pair_te = ovo_scores_te[te_indices, col]
        # Closest to boundary: smallest |score|
        order_te = np.argsort(np.abs(scores_pair_te))[:4]
        near_te = []
        for idx_local in order_te:
            g_idx = int(te_indices[idx_local])
            near_te.append({
                "test_idx": g_idx,
                "true_class": CIFAR10_CLASSES[int(y_test[g_idx])],
                "pred_class": CIFAR10_CLASSES[int(te_preds[g_idx])],
                "ovo_score": float(ovo_scores_te[g_idx, col]),
            })
        saved_imgs[f"pair{rank}_te"] = x_test[[x["test_idx"] for x in near_te]]

        # Training support vectors belonging to class i or j closest to the (i,j) boundary
        tr_sv_mask = sv_mask & ((y_tr == i) | (y_tr == j))
        tr_sv_indices = np.where(tr_sv_mask)[0]
        scores_pair_sv = ovo_scores_tr[tr_sv_indices, col]
        order_sv = np.argsort(np.abs(scores_pair_sv))[:4]
        near_sv = []
        for idx_local in order_sv:
            g_idx = int(tr_sv_indices[idx_local])
            near_sv.append({
                "train_sub_idx": g_idx,
                "true_class": CIFAR10_CLASSES[int(y_tr[g_idx])],
                "ovo_score": float(ovo_scores_tr[g_idx, col]),
            })
        saved_imgs[f"pair{rank}_sv"] = x_tr_img[[x["train_sub_idx"] for x in near_sv]]

        pair_err_rate = err_cnt / float((y_test == i).sum() + (y_test == j).sum())
        print(
            f"Pair {rank+1}: {name_i} vs {name_j} | Confusions: {err_cnt} ({pair_err_rate*100:.2f}%) | "
            f"Closest test |score|={abs(near_te[0]['ovo_score']):.4f}",
            flush=True,
        )
        q4b_pairs.append({
            "pair": f"{name_i} vs {name_j}",
            "class_i": name_i,
            "class_j": name_j,
            "total_confusions": err_cnt,
            "i_as_j": int(cm[i, j]),
            "j_as_i": int(cm[j, i]),
            "near_boundary_test": near_te,
            "near_boundary_sv": near_sv,
        })

    np.savez(RESULTS_DIR / "q4b_examples.npz", **saved_imgs)

    # Q4(c): Unsupervised Clustering (no labels during fitting!)
    print("\n=== Q4(c): Unsupervised Clustering Selection (Train + Val, No Labels) ===", flush=True)
    k_candidates = [8, 10, 12, 15]
    clust_selection = []
    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
        km.fit(X_tr)
        va_labels_km = km.predict(X_va)
        sil_km = float(silhouette_score(X_va, va_labels_km))

        gm = GaussianMixture(n_components=k, covariance_type="diag", n_init=3, random_state=SEED)
        gm.fit(X_tr)
        va_labels_gm = gm.predict(X_va)
        sil_gm = float(silhouette_score(X_va, va_labels_gm))

        print(f"[K={k:2d}] KMeans Val Sil={sil_km:.4f} (Inertia={km.inertia_:.0f}) | GMM Val Sil={sil_gm:.4f}", flush=True)
        clust_selection.append({
            "k": k,
            "kmeans_val_silhouette": sil_km,
            "kmeans_inertia": float(km.inertia_),
            "gmm_val_silhouette": sil_gm,
        })

    # Fit final clustering model on training representations (KMeans, K=10 or best silhouette)
    # Pick best (method, K) by validation silhouette score
    best_km = max(clust_selection, key=lambda r: r["kmeans_val_silhouette"])
    best_gm = max(clust_selection, key=lambda r: r["gmm_val_silhouette"])
    if best_km["kmeans_val_silhouette"] >= best_gm["gmm_val_silhouette"]:
        chosen_method = "KMeans"
        chosen_k = best_km["k"]
        final_clust = KMeans(n_clusters=chosen_k, n_init=10, random_state=SEED).fit(X_tr)
    else:
        chosen_method = "GaussianMixture"
        chosen_k = best_gm["k"]
        final_clust = GaussianMixture(n_components=chosen_k, covariance_type="diag", n_init=3, random_state=SEED).fit(X_tr)

    te_clusters = final_clust.predict(X_te)
    te_ari = float(adjusted_rand_score(y_test, te_clusters))
    te_nmi = float(normalized_mutual_info_score(y_test, te_clusters))

    # Contingency table: rows = clusters (0..K-1), cols = true classes (0..9)
    contingency = np.zeros((chosen_k, 10), dtype=int)
    for c_id, y_id in zip(te_clusters, y_test):
        contingency[c_id, y_id] += 1

    # Cluster purities & per-class concentration
    cluster_purity = [float(contingency[c].max() / max(contingency[c].sum(), 1)) for c in range(chosen_k)]
    class_max_cluster_share = {
        CIFAR10_CLASSES[j]: float(contingency[:, j].max() / contingency[:, j].sum()) for j in range(10)
    }

    print(
        f"[Q4c] Selected {chosen_method} (K={chosen_k}) | Test ARI={te_ari:.4f} | Test NMI={te_nmi:.4f}",
        flush=True,
    )

    out = {
        "seed": SEED,
        "representation": "AE-256 (256-dim frozen bottleneck)",
        "train_subset_size": 5000,
        "q4a": {
            "sweep": sweep_results,
            "selected": best_cfg,
            "selected_test_acc": te_acc,
            "per_class_test_acc": per_class_svm,
            "test_confusion_matrix": cm.tolist(),
        },
        "q4b": {
            "top3_difficult_pairs": q4b_pairs,
        },
        "q4c": {
            "selection_sweep": clust_selection,
            "chosen_method": chosen_method,
            "chosen_k": chosen_k,
            "test_ari": te_ari,
            "test_nmi": te_nmi,
            "contingency_table": contingency.tolist(),
            "cluster_purity": cluster_purity,
            "class_max_cluster_share": class_max_cluster_share,
        },
        "elapsed_sec": time.time() - t0,
    }
    with open(RESULTS_DIR / "q4_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nSaved results/q4_results.json", flush=True)


if __name__ == "__main__":
    main()
