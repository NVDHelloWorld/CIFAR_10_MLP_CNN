# Empirical Investigation of Inductive Bias, Memorization, and Representation Learning on CIFAR-10

**Author:** Navdeep Doriya  
**Roll Number:** `M26MER005`  
**Random Seed:** `26005` (derived from all numeric characters of `M26MER005` in order)  
**Repository:** [https://github.com/NVDHelloWorld/CIFAR_10_MLP_CNN](https://github.com/NVDHelloWorld/CIFAR_10_MLP_CNN)  
**Final Commit Hash:** `a7f8e3c8b419`  
**Camera-Ready Report:** [REPORT_CVPR.pdf](REPORT_CVPR.pdf)

---

## Repository Structure

```
├── README.md               # Main repository documentation & reproduction guide
├── environment.yml         # Conda environment specification
├── REPORT.md               # Comprehensive Markdown report with all tables & metrics
├── REPORT_CVPR.pdf         # Official camera-ready 2-column CVPR PDF report
├── report_cvpr.html        # HTML template for generating REPORT_CVPR.pdf
│
├── data_utils.py           # CIFAR-10 loading, stratified split (seed=26005), transformations
├── models.py               # Architectures for Q1 & Q2 (~100k matched budget, CNN, High-Cap MLP)
├── q3_models.py            # Convolutional Autoencoders for Q3 (latent_dim=16, 64, 256)
├── train_utils.py          # Training loops, evaluations, and checkpointing
│
├── run_q1.py               # Runner for Q1 (Q1a MLP vs CNN, Q1b 40% label noise memorization)
├── run_q2.py               # Runner for Q2 (Clean, Spatially Permuted, Grayscale ablations)
├── run_q3.py               # Runner for Q3 (Autoencoders, DAE-256, linear probing)
├── run_q4.py               # Runner for Q4 (SVM C x Kernel sweep, boundary geometry, K-Means)
│
├── make_figures.py         # Generates Figures 1 to 5
├── make_q3_q4_figures.py   # Generates Figures 6 to 10
├── summarize_results.py    # Metric print utility for Q1 & Q2
├── summarize_q3_q4.py      # Metric print utility for Q3 & Q4
│
├── figures/                # Publication figures (Figures 1–10)
│   ├── fig1_q1a_curves.png
│   ├── fig2_q1b_memorization.png
│   ├── fig3_q2_conditions.png
│   ├── fig4_q2_error_confidence.png
│   ├── fig5_q2_confusion_matrices.png
│   ├── fig6_q3_ae_denoising.png
│   ├── fig7_q3b_visuals.png
│   ├── fig8_q4a_svm_sweep.png
│   ├── fig9_q4b_boundary_sv.png
│   └── fig10_q4c_contingency.png
│
└── results/                # Saved splits, subset indices, and JSON logs
    ├── split_seed26005.npz          # Frozen 45k train / 5k val indices
    ├── q4_subset_seed26005.npz      # Frozen stratified 5k SVM training subset
    ├── q1_results.json              # Full Q1 logs
    ├── q2_results.json              # Full Q2 logs
    ├── q3_results.json              # Full Q3 logs
    └── q4_results.json              # Full Q4 logs
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
conda env create -f environment.yml
conda activate cifar10_assignment
```

### 2. Run Experiments
```bash
# Question 1 (Q1a matched budget + Q1b 40% label noise trajectory)
python run_q1.py

# Question 2 (Q2a clean baseline, Q2b spatial permutation, Q2c grayscale ablation)
python run_q2.py

# Question 3 (Q3a autoencoders, Q3b denoising autoencoder, Q3c linear probing)
python run_q3.py

# Question 4 (Q4a SVM sweep, Q4b boundary geometry, Q4c K-Means clustering)
python run_q4.py
```

### 3. Generate Deliverable Figures & PDF
```bash
python make_figures.py
python make_q3_q4_figures.py

# Recompile camera-ready CVPR PDF
msedge --headless=new --disable-gpu --no-pdf-header-footer --print-to-pdf=REPORT_CVPR.pdf report_cvpr.html
```
