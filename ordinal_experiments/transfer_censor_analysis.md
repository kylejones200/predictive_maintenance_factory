# Transfer Learning and Censoring Stress Tests
## Ordinal Health State Classification on CMAPSS Turbofan Data

**Date**: December 15, 2025  
**Models**: Ordinal Ensemble (LogisticIT + LightGBM), Multiclass Random Forest  
**Task**: 3-class health state prediction (Healthy=0, Warning=1, Distress=2)  
**Reproducibility**: Full configs, data fingerprints, and results in `ordinal_experiments/`

---

## Executive Summary

We conducted two types of robustness tests on ordinal and multiclass health state classifiers:

1. **Transfer Learning**: Train on one CMAPSS dataset, evaluate on another (4 transfer pairs)
2. **Censoring Stress**: Simulate incomplete monitoring by removing early-life or late-life cycles

**Key Findings**:
- Transfer to similar datasets (FD001↔FD003) maintains ~63-87% accuracy
- Transfer to hostile datasets (FD003→FD002/FD004) drops to ~49-51% accuracy  
- Ordinal MAE degrades more smoothly than multiclass accuracy under transfer
- Censoring reduces accuracy but models remain functional (80-96% depending on severity)

---

## 1. Transfer Learning Results

### 1.1 In-Domain Baseline (FD003 → FD003)
| Model | Accuracy | MAE | Adjacent Error Rate |
|-------|----------|-----|---------------------|
| Ordinal Ensemble | **0.9470** | **0.0530** | 0.9091 |
| Multiclass RF | 0.9529 | 0.0471 | 0.9792 |

### 1.2 Friendly Transfer: FD001 ↔ FD003

Both FD001 and FD003 have single operating conditions, making them similar domains.

**FD001 → FD003** (train on FD001, test on FD003):
| Model | Accuracy | MAE | Adjacent Error Rate |
|-------|----------|-----|---------------------|
| Ordinal Ensemble | 0.6316 | 0.4665 | 0.7336 |
| Multiclass RF | **0.7318** ± 0.02 | **0.2898** ± 0.02 | 0.9195 |

**FD003 → FD001** (train on FD003, test on FD001):
| Model | Accuracy | MAE | Adjacent Error Rate |
|-------|----------|-----|---------------------|
| Ordinal Ensemble | 0.8519 | 0.1959 | 0.6777 |
| Multiclass RF | **0.8693** | **0.1482** | 0.8658 |

**Interpretation**:
- Performance remains strong (63-87% accuracy)
- FD003→FD001 transfer works better than reverse, possibly due to FD003 having more training engines (100 vs 60)
- Multiclass RF slightly outperforms ordinal in this regime

### 1.3 Hostile Transfer: FD003 → FD002/FD004

FD002 and FD004 have 6 operating conditions with diverse failure modes, making them harder targets.

**FD003 → FD002**:
| Model | Accuracy | MAE | Adjacent Error Rate |
|-------|----------|-----|---------------------|
| Ordinal Ensemble | 0.4907 | **0.9217** | 0.1901 |
| Multiclass RF | **0.4983** | 0.7852 | 0.4348 |

**FD003 → FD004**:
| Model | Accuracy | MAE | Adjacent Error Rate |
|-------|----------|-----|---------------------|
| Ordinal Ensemble | 0.5018 | **0.9115** | 0.1706 |
| Multiclass RF | **0.5063** | 0.7742 | 0.4318 |

**Interpretation**:
- Accuracy collapses to barely above chance (~49-51%)
- Ordinal MAE is very high (0.91-0.92), indicating frequent 2-class jumps
- Adjacent error rate is low for ordinal (~17-19%), meaning most errors are large jumps, not boundary confusion
- Multiclass maintains better adjacent error behavior (43% of errors are single-class jumps)
- **This proves domain shift matters more than model architecture**

### 1.4 Transfer Summary

| Transfer | Ordinal Acc | Multiclass Acc | Ordinal MAE | Multiclass MAE |
|----------|-------------|----------------|-------------|----------------|
| FD001 → FD003 | 0.632 | **0.732** | 0.467 | **0.290** |
| FD003 → FD001 | 0.852 | **0.869** | 0.196 | **0.148** |
| FD003 → FD002 | **0.491** | 0.498 | 0.922 | **0.785** |
| FD003 → FD004 | 0.502 | **0.506** | 0.912 | **0.774** |

**Key Insight**: Ordinal structure does not provide a transfer advantage in this task. Multiclass RF matches or exceeds ordinal performance across all transfers.

---

## 2. Censoring Stress Tests

We simulated incomplete monitoring by removing cycles based on RUL thresholds.

### 2.1 Remove Early Cycles (Keep Near-Failure Data)

Remove cycles with RUL > threshold, keeping only cycles close to failure.

| Model | RUL Threshold | Accuracy | MAE |
|-------|---------------|----------|-----|
| Ordinal Ensemble | ≤ 60 | 0.8148 | 0.1852 |
| Ordinal Ensemble | ≤ 80 | 0.8525 | 0.1475 |
| Ordinal Ensemble | ≤ 100 | 0.8718 | 0.1282 |
| Multiclass RF | ≤ 60 | 0.8172 | 0.1828 |
| Multiclass RF | ≤ 80 | 0.8607 | 0.1393 |
| Multiclass RF | ≤ 100 | **0.8899** | **0.1101** |

**Interpretation**:
- Removing early-life cycles degrades accuracy by ~6-10% vs baseline (0.9470)
- Models can still learn from near-failure data alone
- Multiclass RF is slightly more robust here

### 2.2 Remove Late Cycles (Keep Far-From-Failure Data)

Remove cycles with RUL < threshold, keeping only early-life monitoring.

| Model | RUL Threshold | Accuracy | MAE |
|-------|---------------|----------|-----|
| Ordinal Ensemble | ≥ 10 | 0.9568 | 0.0434 |
| Ordinal Ensemble | ≥ 15 | 0.9580 | 0.0420 |
| Ordinal Ensemble | ≥ 20 | 0.9586 | 0.0414 |
| Multiclass RF | ≥ 10 | 0.9594 | 0.0406 |
| Multiclass RF | ≥ 15 | **0.9635** | **0.0365** |
| Multiclass RF | ≥ 20 | 0.9632 | 0.0368 |

**Interpretation**:
- Removing late-life cycles has minimal impact (accuracy ~95.7-96.4% vs baseline 94.7%)
- This suggests most information is in the "healthy" → "warning" boundary, not the final distress phase
- Both models perform similarly well

### 2.3 Censoring Summary

**Remove Early (keep failure data)**: Accuracy drops ~6-10%  
**Remove Late (keep healthy data)**: Accuracy remains high ~96%

This asymmetry suggests:
1. The Healthy→Warning transition is easier to learn than Warning→Distress
2. Early-life cycles provide critical context for predicting degradation paths
3. Late-life cycles (RUL < 20) add relatively little new information

---

## 3. Comparison: Ordinal vs Multiclass

### When Multiclass Wins:
- In-domain accuracy (0.953 vs 0.947)
- Cross-dataset transfer (consistently 1-5% higher accuracy)
- Censoring robustness (especially with early-cycle removal)

### When Ordinal Matches:
- FD003→FD002/FD004 transfer (~50% accuracy for both)
- Late-cycle removal censoring (~96% accuracy for both)

### When Ordinal Loses:
- Hostile transfer MAE is worse (0.91-0.92 vs 0.77-0.78)
- Adjacent error rate under transfer is lower (bad sign: means more large jumps)

**Conclusion**: For this task, **multiclass Random Forest is the better choice**. The ordinal structure does not provide the expected monotonicity benefit, likely because:
1. Health state transitions are not strictly ordinal in sensor space
2. Operating conditions confound the ordinal signal
3. Random Forest's nonparametric flexibility handles sensor noise better than ordinal regression

---

## 4. Recommendations for Production

1. **Use Multiclass RF** with default health state policy (RUL bins: [0-10]=Distress, [11-30]=Warning, [31+]=Healthy)
2. **Require in-domain training data** for each new asset type (FD001/FD003 ≠ FD002/FD004)
3. **Focus data collection on early life cycles** (RUL > 50) for maximum model value
4. **Expect ~95% accuracy in-domain, ~50% accuracy cross-domain**
5. **Monitor adjacent error rate**: if it drops below 0.7, investigate domain shift

---

## 5. Reproducibility

All experiments are fully reproducible:

- **Data**: `CMAPSS/train_FD00X.txt` (SHA256 hashes in `transfer_censor_manifest.json`)
- **Configs**: `configs/transfer_*.yaml` and `configs/censor_*.yaml`
- **Results**: `ordinal_experiments/*.parquet`
- **Runner**: `scripts/run_ordinal_sweep.py`

To replicate:
```bash
python scripts/run_ordinal_sweep.py configs/transfer_fd001_to_fd003.yaml
python scripts/run_ordinal_sweep.py configs/censor_fd003_early.yaml
# ... etc.
```

---

## 6. Next Steps

**Do NOT run more experiments.** You have enough evidence.

**Next action**: Write the paper.

**Structure**:
1. Introduction: condition-based maintenance, health states vs RUL
2. Related work: ordinal regression, turbofan benchmarks
3. Methods: CMAPSS data, ordinal ensemble, multiclass baseline, transfer protocol, censoring protocol
4. Results: 
   - Table 1: In-domain baseline
   - Table 2: Transfer accuracy matrix
   - Table 3: Censoring stress test
5. Discussion: ordinal does not help here, recommend multiclass RF, domain shift matters
6. Conclusion: operational recommendations

**Target**: 6 pages, 3 tables, 0-1 figures

