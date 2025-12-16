# Ordinal Health State Classification Experiments

This folder contains all reproducible experiments for ordinal health state prediction on NASA CMAPSS turbofan engine data.

## Experiment Suite (690 total runs)

### 1. In-Domain Performance
- **File**: `fd_all_ordinal_results.parquet` (40 runs)
- **What**: Train and test on same dataset (FD001-FD004)
- **Finding**: 94-95% accuracy in-domain, ordinal and multiclass perform similarly

### 2. Label Policy Sensitivity  
- **File**: `fd003_ordinal_policy_results.parquet` (30 runs)
- **What**: Vary RUL bins (default, early_warning, late_warning)
- **Finding**: Accuracy shifts 10-15% based on policy; MAE more stable

### 3. Hyperparameter Robustness
- **File**: `fd003_ordinal_hparam_results.parquet` (490 runs)
- **What**: Sweep LightGBM params, sensor subsets, train/test splits
- **Finding**: All-sensor models outperform subset models; LightGBM params matter little

### 4. Ordinal vs Multiclass Baseline
- **File**: `../results/sweeps/fd003_ordinal_vs_multiclass/results.parquet` (10 runs)
- **What**: Direct comparison on FD003
- **Finding**: Multiclass RF matches or exceeds ordinal ensemble

### 5. Transfer Learning (24 runs)
Train on one dataset, evaluate on another:

| Transfer | Ordinal Acc | Multiclass Acc | Files |
|----------|-------------|----------------|-------|
| FD001 → FD003 | 63.2% | **73.2%** | `transfer_fd001_to_fd003_results.parquet` |
| FD003 → FD001 | 85.2% | **86.9%** | `transfer_fd003_to_fd001_results.parquet` |
| FD003 → FD002 | 49.1% | **49.8%** | `transfer_fd003_to_fd002_results.parquet` |
| FD003 → FD004 | 50.2% | **50.6%** | `transfer_fd003_to_fd004_results.parquet` |

**Key Finding**: Domain shift collapses performance to ~50% (chance) for FD002/FD004. Multiclass RF is more robust.

### 6. Censoring Stress Tests (90 runs)
Simulate incomplete monitoring:

- **Remove Early Cycles** (keep near-failure): `censor_fd003_early_results.parquet` (72 runs)
  - RUL ≤ 60/80/100 → 81-89% accuracy
  
- **Remove Late Cycles** (keep far-from-failure): `censor_fd003_late_results.parquet` (18 runs)
  - RUL ≥ 10/15/20 → 96% accuracy (minimal degradation!)

**Key Finding**: Early-life cycles are critical for learning degradation patterns. Late-life cycles add little new information.

---

## Reproducibility

All experiments are fully reproducible using:

1. **Data**: `CMAPSS/train_FD00X.txt` (SHA256 hashes in manifests)
2. **Configs**: `configs/*.yaml` 
3. **Runner**: `scripts/run_ordinal_sweep.py`
4. **Manifests**: 
   - `ordinal_manifest.json` (in-domain + policy + hyperparameter sweeps)
   - `transfer_censor_manifest.json` (transfer + censoring experiments)

### To Replicate a Single Experiment:
```bash
python scripts/run_ordinal_sweep.py configs/transfer_fd001_to_fd003.yaml
```

### To Replicate All Experiments:
```bash
for cfg in configs/fd_all_ordinal_sweep.yaml \
           configs/fd003_ordinal_policy_sweep.yaml \
           configs/fd003_ordinal_sweep.yaml \
           configs/fd003_ordinal_vs_multiclass.yaml \
           configs/transfer_*.yaml \
           configs/censor_*.yaml; do
  python scripts/run_ordinal_sweep.py "$cfg"
done
```

---

## Analysis Documents

- **`ordinal_results_notes.md`**: Initial analysis of in-domain, policy, and hyperparameter sweeps
- **`transfer_censor_analysis.md`**: Complete analysis of transfer learning and censoring stress tests
- **`task.md`**: Original experiment plan and design decisions

---

## Key Conclusions

1. **Multiclass Random Forest is the recommended model** for this task
   - Matches or exceeds ordinal ensemble across all experiments
   - More robust to domain shift and censoring
   - Simpler to deploy (no ensemble, no ordinal library)

2. **Domain matters more than model architecture**
   - In-domain: 94-95% accuracy
   - Cross-domain (FD001↔FD003): 63-87% accuracy
   - Cross-domain (FD003→FD002/FD004): 49-51% accuracy (collapse to chance)

3. **Early-life monitoring is critical**
   - Removing RUL > 100 cycles reduces accuracy by 6-10%
   - Removing RUL < 20 cycles has minimal impact (~1%)
   - Focus data collection on RUL 50-150 for maximum value

4. **Label policy matters**
   - Changing RUL bins shifts accuracy by 10-15%
   - MAE is more stable across policies
   - Recommend default policy: [0-10]=Distress, [11-30]=Warning, [31+]=Healthy

---

## Production Recommendations

1. Train separate models for each asset type (do not transfer across FD001-004)
2. Use Multiclass RandomForest with 200 trees
3. Use default label policy ([0-10], [11-30], [31+])
4. Require sensor coverage (all 14 sensors preferred)
5. Prioritize early-life cycle data collection (RUL > 50)
6. Expect ~95% accuracy in-domain, monitor for domain shift if adjacent error rate drops below 0.7

---

## Files in This Folder

```
ordinal_experiments/
├── README.md                                      (this file)
├── task.md                                        (experiment design)
├── ordinal_manifest.json                          (in-domain experiments metadata)
├── transfer_censor_manifest.json                  (transfer+censoring metadata)
├── ordinal_results_notes.md                       (initial analysis)
├── transfer_censor_analysis.md                    (transfer+censoring analysis)
├── fd_all_ordinal_results.parquet                 (in-domain FD001-004)
├── fd003_ordinal_policy_results.parquet           (label policy sweep)
├── fd003_ordinal_hparam_results.parquet           (hyperparameter sweep)
├── transfer_fd001_to_fd003_results.parquet        (transfer experiments)
├── transfer_fd003_to_fd001_results.parquet
├── transfer_fd003_to_fd002_results.parquet
├── transfer_fd003_to_fd004_results.parquet
├── censor_fd003_early_results.parquet             (censoring experiments)
└── censor_fd003_late_results.parquet
```

---

**Status**: All 690 experiments complete ✓  
**Next**: Write the paper  
**Contact**: See main repo README for project details

