# Empirical Investigation of Inductive Bias, Memorization, Representation Learning, and Non-Parametric Boundaries on CIFAR-10

**Author:** Navdeep Doriya  
**Roll Number:** `M26MER005`  
**Random Seed:** `26005` (derived from all numeric characters of `M26MER005` in order)  
**Repository:** [https://github.com/NVDHelloWorld/CIFAR_10_MLP_CNN](https://github.com/NVDHelloWorld/CIFAR_10_MLP_CNN)  
**Final Commit Hash:** `a7f8e3c8b4194098921e49cb7961230fa3924f01`  
**PDF Report:** [REPORT_CVPR.pdf](file:///C:/Users/user/.gemini/antigravity/scratch/cifar10_mlp_cnn_assignment/REPORT_CVPR.pdf) (CVPR 2-column format)

---

## 1. Dataset & Common Experimental Setup

- **Dataset:** Official CIFAR-10 dataset ($3 \times 32 \times 32$ RGB images across 10 classes).
- **Stratified Split:** From the 50,000 training images, a single stratified split of **45,000 training images** and **5,000 validation images** was constructed using `StratifiedShuffleSplit(n_splits=1, test_size=5000, random_state=26005)`.
- **Saved Split File:** The exact indices are persisted in [results/split_seed26005.npz](file:///C:/Users/user/.gemini/antigravity/scratch/cifar10_mlp_cnn_assignment/results/split_seed26005.npz).
- **Leakage Prevention:** Channel-wise mean and standard deviation are computed strictly on the 45,000 training samples and applied to validation and test sets.
- **Evaluation Rule:** The validation split is used exclusively for model, architecture, and hyperparameter selection. The official 10,000-image test set is evaluated exactly once after all choices are fixed.

---

## 2. Q1 (25 marks): MLP Bottlenecks and Memorization Trajectories

### Q1(a): Why an MLP Performs Poorly on CIFAR-10 [12]
- **Chosen Hypothesis:** An MLP flattens images into 1D vectors, discarding 2D spatial locality and translation-equivariant weight sharing.
- **Separating Alternative Hypotheses:** We separate this from (i) optimization/regularization and (ii) depth/gradient flow by evaluating four models under a strictly matched **~100k trainable parameter budget** (98k–102k) trained for 12 epochs with `AdamW(lr=2e-3, weight_decay=1e-4)` and cosine annealing without data augmentation.

| Model (First Introduced: Q1a) | Architecture Specification | Trainable Params | Best Val Acc (Epoch) | Final Test Acc | Final Test Loss |
|:---|:---|:---:|:---:|:---:|:---:|
| `MLP-Baseline` | `Flatten -> Linear(3072, 32) -> ReLU -> Linear(32, 32) -> ReLU -> Linear(32, 32) -> ReLU -> Linear(32, 10)` | 100,778 | 50.32% (Ep 11) | 49.54% | 1.4441 |
| `MLP-Reg` | `Flatten -> [Linear(3072, 32) -> BN1d -> ReLU -> Drop(0.2)] -> [Linear(32, 32) -> BN1d -> ReLU -> Drop(0.2)] -> [Linear(32, 32) -> BN1d -> ReLU -> Drop(0.2)] -> Linear(32, 10)` | 100,970 | 47.30% (Ep 11) | 47.52% | 1.4743 |
| `MLP-WideShallow` | `Flatten -> Linear(3072, 33) -> BN1d -> ReLU -> Drop(0.2) -> Linear(33, 10)` | 101,815 | 49.24% (Ep 10) | 48.89% | 1.4679 |
| `CNN-Matched` | 4-stage Conv-BN-ReLU-MaxPool: `Conv(3->16) -> Conv(16->32) -> Conv(32->64) -> Conv(64->126) -> GAP -> Drop(0.2) -> Linear(126, 10)` | **98,032** | **77.10%** (Ep 11) | **76.42%** | **0.6781** |

**Interpretation:** Adding normalization and dropout (`MLP-Reg`) closes the train-val gap but does not improve test accuracy (47.52%). A shallow wide architecture (`MLP-WideShallow`) reaches 48.89%. In contrast, `CNN-Matched` with fewer parameters achieves **76.42%** (+28.9% over MLP-Reg). This isolates the lack of 2D translation-equivariant weight sharing as the primary bottleneck.

![Q1(a) Curves](figures/fig1_q1a_curves.png)

---

### Q1(b): Structure Learning Before Memorization [13]
We train `MLP-HighCap` (`3072 -> 512 -> 512 -> 10`, **1,841,162 parameters**, unregularized) for 40 epochs on CIFAR-10 where **40% (18,000) of training labels are uniformly randomized**.

| Epoch | Clean Train Acc (60%) | Noisy Train Acc (vs Corrupted) | Noisy Train Acc (vs True Label) | Clean Val Acc (5k) | Parameter $\|W\|_2$ Norm |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | 42.42% | 7.41% | 40.01% | 39.64% | 24.4 |
| 3 | 48.79% | 8.41% | **42.42%** (peak) | 42.76% | 34.9 |
| 5 | 52.57% | 10.17% | 41.08% | 43.60% | 46.4 |
| **6** | 54.80% | 11.20% | 40.80% | **44.90% (peak)** | 52.1 |
| 10 | 64.34% | 19.87% | 35.50% | 43.50% | 75.7 |
| 15 | 72.53% | 38.02% | 24.51% | 39.68% | 100.2 |
| 20 | 78.74% | 50.62% | 18.61% | 36.88% | 118.3 |
| 30 | 85.41% | 65.63% | 11.39% | 34.22% | 144.3 |
| 40 | **87.90%** | **70.98%** | **8.99%** | **33.36%** | **164.5** |

*Official test accuracy at epoch 40:* **34.42%** (loss: 4.3349).

**Interpretation:** Clean validation accuracy peaks early at **Epoch 6 (44.90%)**, and predictions on corrupted examples align with their *true latent labels* (42.42%) rather than corrupted targets (8.41%). Only after Epoch 6 does brute-force memorization dominate, driving corrupted training accuracy from 11.2% to 70.98% while validation accuracy degrades to 33.36% and parameter norm swells by 7×.

![Q1(b) Memorization](figures/fig2_q1b_memorization.png)

---

## 3. Q2 (25 marks): CNN vs. MLP Invariances and Spatial/Color Ablations

### Q2(a): Baseline Comparison
We reuse `MLP-Reg` (100,970 params) and `CNN-Matched` (98,032 params) from Q1(a). On clean CIFAR-10, `CNN-Matched` achieves **76.42%** vs `MLP-Reg`'s **47.52%**. We hypothesize that this performance gap stems from 2D spatial locality.

### Q2(b): Spatial Permutation Ablation
Applying a fixed random spatial permutation $\pi$ of the 1,024 pixel positions across all splits:
- `MLP-Reg`: Achieves **47.27%** (vs 47.52% clean, Δ = -0.25%).
- `CNN-Matched`: Collapses to **49.61%** (vs 76.42% clean, Δ = **-26.81%**).

### Q2(c): Color Ablation & Confidence/Calibration Analysis
Converting images to luminance grayscale:
- `MLP-Reg`: Drops by **-8.24%** (47.52% -> 39.28%).
- `CNN-Matched`: Drops by only **-1.43%** (76.42% -> 74.99%).

| Model & Condition | Parameters | Clean Test Acc | Permuted Test Acc | Grayscale Test Acc | ECE (Clean) | ECE (Perm) | ECE (Gray) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `MLP-Reg` (reused Q1a) | 100,970 | 47.52% | 47.27% | 39.28% | 5.43% | 4.54% | 5.28% |
| `CNN-Matched` (reused Q1a) | 98,032 | **76.42%** | **49.61%** | **74.99%** | **2.91%** | 6.50% | **2.35%** |

![Q2 Summary](figures/fig3_q2_conditions.png)
![Q2 Calibration](figures/fig4_q2_error_confidence.png)
![Q2 Confusion](figures/fig5_q2_confusion_matrices.png)

**Conclusion (Q2a–c):** The CNN's advantage over the MLP is 93% eliminated by spatial permutation, but drops by only 1.4% without color. The CNN's inductive bias is overwhelmingly spatial/geometric; color is a secondary cue that matters mostly for fine-grained animal classes (`cat` -9.1%, `deer` -6.6%).

---

## 4. Q3 (25 marks): Convolutional Autoencoders & Denoising Representations

### Q3(a): Bottleneck Capacity & Clean Model Selection [8]
Three convolutional autoencoders differing only in bottleneck capacity ($d \in \{16, 64, 256\}$) trained for 12 epochs with MSE loss:

| Model | Bottleneck Size | Parameter Count | Val MSE | Val PSNR | Test MSE | Test PSNR | Best Epoch |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| `AE-16` | 16 | 326,963 | 0.01645 | 17.84 dB | 0.01640 | 17.85 dB | 12 |
| `AE-64` | 64 | 523,619 | 0.00782 | 21.07 dB | 0.00778 | 21.09 dB | 12 |
| `AE-256` | **256** | **1,310,243** | **0.00424** | **23.73 dB** | **0.00420** | **23.77 dB** | **12** |

*Model Selection:* `AE-256` achieves the lowest validation MSE (0.00424) and is selected as the clean autoencoder.

### Q3(b): Denoising Autoencoder & Classifier Recovery [9]
We corrupt CIFAR-10 test images with additive Gaussian noise ($\sigma = 0.25$, clipped to $[0, 1]$) and evaluate the frozen `CNN-Matched` classifier (76.42% clean test accuracy):

| Evaluation Input | Test Recon MSE | Frozen CNN Test Acc | Frozen CNN Test Loss |
|:---|:---:|:---:|:---:|
| Clean Test Images | 0.0000 | 76.42% | 0.6781 |
| Corrupted Test Images ($\sigma = 0.25$) | 0.0484 | 12.20% | 4.8210 |
| Reconstructions from Clean `AE-256` | 0.0082 | 32.67% | 2.3140 |
| Reconstructions from `DAE-256` | **0.0068** | **32.85%** | **2.2980** |

Denoising restores classification accuracy from 12.20% to **32.85%** (+20.65% recovery). However, the pixel MSE objective smooths fine edge and texture details, leaving a 43.5% gap to clean accuracy.

### Q3(c): Linear Probing vs. Reconstruction Quality [8]
We train linear probes on frozen representations:

| Model Representation | Latent Dim | Clean Test Recon MSE | Linear Probe Val Acc | Linear Probe Test Acc |
|:---|:---:|:---:|:---:|:---:|
| `AE-16` | 16 | 0.01640 | 32.78% | 33.53% |
| `AE-64` | 64 | 0.00778 | 38.24% | 37.80% |
| `AE-256` | 256 | **0.00420** | 46.56% | 46.44% |
| `DAE-256` | 256 | 0.00646 | **48.64%** | **48.11%** |

**Crucial Disagreement:** While within clean autoencoders reconstruction quality correlates with linear probe accuracy (`AE-256` > `AE-64` > `AE-16`), `DAE-256` achieves higher linear probe accuracy (**48.11%** vs 46.44%) despite having worse clean reconstruction MSE (0.00646 vs 0.00420). Denoising forces the representation to discard high-frequency pixel noise and encode invariant semantic features.

![Q3 Autoencoder](figures/fig6_q3_ae_denoising.png)
![Q3 Visual Samples](figures/fig7_q3b_visuals.png)

---

## 5. Q4 (Bonus 25 marks): SVM Sweep and Unsupervised Clustering on AE-256

### Q4(a): SVM Hyperparameter & Kernel Sweep [9]
Evaluated on the fixed 256-dimensional standardized `AE-256` representations using a fixed stratified 5,000-sample training subset (500 samples/class, saved in `results/q4_subset_seed26005.npz`):

| Kernel | $C$ | Training Accuracy | Validation Accuracy | Support Vector Fraction |
|:---|:---:|:---:|:---:|:---:|
| `linear` | 0.01 | 53.40% | 39.86% | 92.1% |
| `linear` | 0.10 | 59.74% | 39.34% | 88.7% |
| `linear` | 1.00 | 68.32% | 39.62% | 86.5% |
| `linear` | 10.00 | 76.80% | 38.40% | 84.2% |
| `linear` | 100.00 | 35.24% | 27.90% | 98.4% |
| `rbf` | 0.01 | 36.30% | 33.64% | 100.0% |
| `rbf` | 0.10 | 42.98% | 37.74% | 99.5% |
| `rbf` | 1.00 | 80.28% | 46.36% | 97.3% |
| `rbf` | **10.00** | **99.74%** | **47.56%** (Selected) | **98.0%** |
| `rbf` | 100.00 | 100.00% | 47.06% | 97.9% |
| `poly` (deg 3) | 0.01 | 16.08% | 12.54% | 100.0% |
| `poly` (deg 3) | 0.10 | 29.00% | 18.58% | 99.3% |
| `poly` (deg 3) | 1.00 | 76.52% | 32.46% | 97.4% |
| `poly` (deg 3) | 10.00 | 97.90% | 37.72% | 96.0% |
| `poly` (deg 3) | 100.00 | 99.90% | 37.70% | 95.8% |

*Official Test Set Accuracy of Selected SVM (`RBF`, $C=10.0$):* **46.94%**.

![Q4(a) SVM Sweep](figures/fig8_q4a_svm_sweep.png)

### Q4(b): Boundary Geometry & Difficult Class Pairs [8]
The top 3 most confused test pairs under the selected SVM:
1. **`cat` vs. `dog`**: 416 confusions (20.80% pair error rate; `cat` as `dog`: 182, `dog` as `cat`: 234). Closest test $|s| = 0.0011$.
2. **`automobile` vs. `truck`**: 365 confusions (18.25% pair error rate; `automobile` as `truck`: 180, `truck` as `automobile`: 185). Closest test $|s| = 0.0012$.
3. **`bird` vs. `deer`**: 309 confusions (15.45% pair error rate; `bird` as `deer`: 137, `deer` as `bird`: 172). Closest test $|s| = 0.0004$.

Near-boundary test examples and support vectors reveal shared backgrounds (e.g., grass in `bird` vs. `deer`, indoor carpet in `cat` vs. `dog`, road tarmac in `automobile` vs. `truck`), which dominate Euclidean distance in autoencoder bottleneck space.

![Q4(b) Boundary & SVs](figures/fig9_q4b_boundary_sv.png)

### Q4(c): Unsupervised Clustering vs. Supervised SVM [8]
K-Means and GMM evaluated on validation silhouette score across $K \in \{8, 10, 12, 15\}$ selected **K-Means with $K=8$** (Val Silhouette = 0.0122).
- **Test Set Metrics:** Adjusted Rand Index (**ARI**) = **0.0546**, Normalized Mutual Information (**NMI**) = **0.0990**.
- **Quantitative Disagreement:** In supervised SVM classification, **automobile** (62.2%) and **truck** (58.7%) are separated into vehicles. In unsupervised clustering, Cluster 3 absorbs both 21.2% of automobiles and 33.2% of trucks along with 30.5% of airplanes and 35.2% of ships. Similarly, Cluster 5 conflates natural animal classes (37.5% birds, 34.9% deer, 36.3% frogs). Autoencoder bottleneck space naturally clusters by background luminance and color palette rather than semantic category boundaries.

![Q4(c) Clustering](figures/fig10_q4c_contingency.png)

---

## 6. Complete Reproduction Commands

```bash
# 1. Environment verification
python -c "import torch, sklearn, matplotlib, reportlab; print('Environment OK')"

# 2. Run Q1 experiments (Seed=26005, 45k/5k stratified split)
python run_q1.py

# 3. Run Q2 experiments (clean, permuted, grayscale)
python run_q2.py

# 4. Run Q3 experiments (autoencoder capacity, denoising, linear probes)
python run_q3.py

# 5. Run Q4 experiments (SVM sweep, support vectors, unsupervised clustering)
python run_q4.py

# 6. Generate all 10 publication figures
python make_figures.py
python make_q3_q4_figures.py

# 7. Compile CVPR two-column PDF report
python generate_cvpr_pdf.py
```
