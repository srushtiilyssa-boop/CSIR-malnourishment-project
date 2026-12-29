# Child Undernutrition Risk Screening (Multimodal & Federated Learning)

An end-to-end multimodal machine learning and privacy-preserving federated learning pipeline for early child undernutrition risk screening, paired with a two-page Gradio web application designed for frontline ASHA workers.

## Key Highlights
- **Leakage-Controlled Design:** Target (`undernutrition_risk`) is derived from WHO growth standards (`WAZ`, `HAZ`, `WHZ`/`BMIFA < -2` via `pygrowup`). Because `weight_g` and `height_cm` define the target, they are strictly excluded from all model inputs; models use only `age_months`, `gender`, `head_circumference_cm`, `waist_circumference_cm`, and multi-view child photos.
- **Child-Level Stratified Splits:** `512` children (`358` train / `77` val / `77` test) split at the child level so no subject's photos appear across multiple splits.
- **Multimodal Cross-Attention:** Combines a shared `ResNet18` image encoder + `AttentionPooling` over up to 5 photo views with a tabular MLP via 4-head `MultiheadAttention`, achieving **0.823 test ROC-AUC** (`0.541` PR-AUC, `79.2%` accuracy at `t=0.52`; `78.6%` sensitivity at `t=0.50`).
- **Federated Learning (5 Clients):** Simulates `FedAvg` and `FedProx` under IID and non-IID (Dirichlet `alpha=0.5`) clinic distributions. Combining Focal Loss, per-client balanced sampling, 5 views, and Youden's J threshold tuning reaches **0.849 test ROC-AUC** (`FedAvg`, `92.9%` sensitivity) and **0.831 test ROC-AUC / 0.746 balanced accuracy** (`FedProx`, `85.7%` sensitivity) without centralizing raw photos.
- **ASHA Worker Demo App:** Two-page Gradio UI (`app/demo_app.py`) supporting both **Values Only** (tabular Logistic Regression) and **Values + Images** (Cross-Attention Multimodal) with plain-language care recommendations.

---

## Project Structure

```text
├── app/
│   └── demo_app.py                  # Two-page ASHA screening Gradio app
├── paper/
│   ├── demo_project_report.md       # 5-page summary report (Markdown)
│   └── demo_project_report.pdf      # 5-page summary report (PDF)
├── scripts/
│   ├── 01_dataset_audit.py          # Raw image MD5 audit & integrity check
│   ├── 02_child_image_mapping.py    # Child-to-image mapping across folders
│   ├── 03_build_child_multimodal_dataset.py
│   ├── 04_construct_nutritional_target.py   # WHO z-scores via pygrowup
│   ├── 05_create_splits.py          # Child-level stratified 70/15/15 splits
│   ├── 06_tabular_baselines.py      # LogReg, RF, GB, MLP (full vs non-leaky)
│   ├── 07_image_single_view_baseline.py
│   ├── 08_multiview_image_model.py
│   ├── 09_multimodal_fusion.py
│   ├── 11_advanced_multimodal_fusion.py     # Concat vs Gated vs Cross-Attention
│   ├── 12_advanced_ablation.py              # Image-only vs Tabular vs Multimodal
│   ├── 13_threshold_tuning.py               # Youden's J tuning & ROC/PR curves
│   ├── 14_federated_learning.py             # Baseline 5-client FedAvg & FedProx
│   ├── 16_federated_threshold_tuning.py     # FL + Youden's J threshold tuning
│   └── 17_federated_advanced.py             # Focal Loss + balanced sampling + 5 views
├── src/
│   ├── data/                        # Reusable MultimodalDataset & preprocessing
│   ├── evaluation/                  # Classification metrics
│   ├── models/                      # ResNet18, AttentionPooling, TabularMLP, Fusion
│   └── training/                    # FedAvg aggregation & IID/non-IID partitioning
└── data/
    ├── mappings/                    # Audit & child-image mapping reports
    ├── processed/                   # Processed metadata & feature_sets.json
    └── splits/                      # Train / validation / test CSVs
```

*(Large folders `data/raw/`, `aran dataset/`, `checkpoints/`, and virtual environments `.venv/` / `.venv_cuda/` are excluded via `.gitignore`.)*

---

## Results Summary (Held-Out Test Set, `n = 77`)

### Centralized Progression
| Model | Test ROC-AUC | Sensitivity | Specificity | F1 |
|---|---:|---:|---:|---:|
| Tabular Full (MLP — with leakage) | 0.983 | 0.786 | 0.984 | 0.846 |
| Tabular Non-Leaky (LogReg) | 0.811 | 0.786 | 0.651 | 0.468 |
| Single-View Image (MobileNetV3) | 0.540 | 0.143 | 0.746 | 0.125 |
| Multi-View Image (Mean Pool, 4v) | 0.599 | 0.357 | 0.841 | 0.345 |
| Adv. Fusion — Concat (ResNet18) | 0.531 | 0.143 | 0.921 | 0.190 |
| Adv. Fusion — Gated (ResNet18) | 0.582 | 0.786 | 0.222 | 0.297 |
| Adv. Fusion — Cross-Attention | 0.804 | 0.714 | 0.683 | 0.455 |
| **Final Cross-Attention (`t = 0.50`)** | **0.823** | **0.786** | **0.762** | **0.550** |
| **Final Cross-Attention (`t = 0.52`)** | **0.823** | **0.643** | **0.825** | **0.529** |

![ROC Curve — Cross-Attention Multimodal](results/roc_curve.png)
![Precision-Recall Curve — Cross-Attention Multimodal](results/pr_curve.png)

### Advanced Federated Learning (5 Clients, 15 Rounds)
| Distribution | Method | Threshold | Test ROC-AUC | Sensitivity | Specificity | Balanced Acc |
|---|---|---:|---:|---:|---:|---:|
| IID | FedAvg | 0.519 | 0.786 | 0.786 | 0.603 | 0.694 |
| IID | FedProx | 0.568 | 0.790 | 0.571 | 0.841 | 0.706 |
| **Non-IID** | **FedAvg** | 0.042 | **0.849** | **0.929** | 0.492 | 0.710 |
| **Non-IID** | **FedProx** | 0.169 | **0.831** | **0.857** | **0.635** | **0.746** |

![Federated Learning Convergence](results/federated_convergence.png)
![Advanced Federated Learning Convergence](results/federated_advanced_convergence.png)

---

## Quick Start

1. **Create & activate Python environment** (PyTorch + torchvision, scikit-learn, pandas, gradio, pygrowup, matplotlib, pillow).
2. **Place the ARAN dataset** in `data/raw/` and run `scripts/01` through `scripts/05` to reproduce splits, or use the existing `data/splits/`.
3. **Train the centralized model** (saves `checkpoints/best_cross_attention_model.pt`):
   ```bash
   python scripts/13_threshold_tuning.py
   ```
4. **Run the ASHA Screening Demo App**:
   ```bash
   python app/demo_app.py
   ```
   Open `http://127.0.0.1:7860` in your browser.
