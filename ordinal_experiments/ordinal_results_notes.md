## Ordinal ensemble experiments on CMAPSS (FD001–FD004)

This note summarizes the ordinal ensemble tests and records exactly what was run,
so the same evidence can be reproduced later.

All referenced results live in this folder as Parquet snapshots and are tied to
raw-data and config hashes in `ordinal_experiments/ordinal_manifest.json`.

### 1. FD003 hyperparameter and sensor sweeps

Config: `configs/fd003_ordinal_sweep.yaml`  
Results: `ordinal_experiments/fd003_ordinal_hparam_results.parquet`

Model: mord.LogisticIT + LightGBM L1 regressor, averaged as ordinal predictions.  
Data: CMAPSS FD003, Health/Warning/Distress labels from the default RUL policy.

Key findings:

- **Seed stability**: Accuracy and MAE are effectively stable across seeds.
  - Accuracy means per seed are in a narrow band (~0.937–0.940) with std ≈ 0.007–0.008.
  - MAE means per seed are ~0.061–0.064 with similar variability.
- **Sensor coverage matters more than hyperparameters**:
  - All sensors:
    - Accuracy mean ≈ 0.9449, MAE mean ≈ 0.0553.
  - Curated 6‑sensor subset:
    - Accuracy mean ≈ 0.9310, MAE mean ≈ 0.0701.
  - Dropping sensors consistently hurts both accuracy and MAE more than any of the
    LightGBM hyperparameter changes tested.
- **Hyperparameters have small, second‑order effects**:
  - Varying `num_boost_round` (50 vs 100) and `learning_rate` (0.05 vs 0.1) produces
    only small shifts in metrics compared to sensor coverage or label policy.

Conclusion: the FD003 ordinal ensemble is robust to seeds and modest boosting
hyperparameter changes; the primary sensitivity is to which sensors are available.

### 2. FD003 label‑policy sensitivity

Config: `configs/fd003_ordinal_policy_sweep.yaml`  
Results: `ordinal_experiments/fd003_ordinal_policy_results.parquet`

Label policies:

- `default`: RUL bins [-1, 10, 30, ∞) → labels [2, 1, 0].
- `early_warning`: [-1, 5, 25, ∞) → more aggressive early warnings.
- `late_warning`: [-1, 15, 40, ∞) → more relaxed warnings.

Results (averaged over seeds, per policy):

- default: accuracy ≈ 0.9470, MAE ≈ 0.0530.
- early_warning: accuracy ≈ 0.9579, MAE ≈ 0.0421.
- late_warning: accuracy ≈ 0.9294, MAE ≈ 0.0708.

Conclusion: performance depends even more on the **label policy** than on the
model hyperparameters. Tightening the early‑warning thresholds improves both
classification accuracy and ordinal MAE; loosening them degrades both. The same
ordinal model behaves very differently under different policies, which is a
crucial operational fact.

### 3. Cross‑dataset behavior (FD001–FD004)

Config: `configs/fd_all_ordinal_sweep.yaml`  
Results: `ordinal_experiments/fd_all_ordinal_results.parquet`

Same model and label policy as FD003; runs repeated on FD001–FD004 with
multiple seeds.

Per‑dataset results:

- FD001: accuracy ≈ 0.9355, MAE ≈ 0.0647.
- FD002: accuracy ≈ 0.9047, MAE ≈ 0.1011.
- FD003: accuracy ≈ 0.9470, MAE ≈ 0.0530.
- FD004: accuracy ≈ 0.9040, MAE ≈ 0.1053.

Within each dataset, metrics are effectively identical across seeds in this setup.

Conclusion: the ordinal ensemble generalizes well on FD001 and FD003 under the
chosen policy, but FD002 and FD004 are distinctly harder. Performance drops
by several points and MAE rises by ~0.04–0.05 on those subsets.

### 4. What this evidence supports

These sweeps already support three strong claims:

1. **Stability under seeds and small hyperparameter changes**: The ordinal
   ensemble does not depend on lucky random draws.
2. **Strong dependence on sensor coverage**: Removing informative sensors
   produces clear, monotone degradation in accuracy and MAE.
3. **Even stronger dependence on label policy**: The choice of Health/Warning/
   Distress thresholds can improve or degrade metrics more than any of the
   model tuning done here.

At this point, more sweeps of the same kind add little value; they confirm
patterns already visible in these tables.

### 5. Recommended next experiments (not yet run)

These are the next axes to vary, as outlined in `ordinal_experiments/task.md`:

1. **Multiclass baseline**: Train a standard multiclass classifier with the
   same features and splits. Compare overall accuracy and confusion between
   adjacent states vs the ordinal ensemble.
2. **Transfer tests across FD subsets**: Train on FD001, evaluate on FD003.
   Train on FD003, evaluate on FD002 or FD004. Keep the label policy fixed and
   compare degradation to the multiclass baseline.
3. **Censoring stress tests**: Artificially censor early and late life cycles,
   recompute metrics, and observe whether ordinal MAE degrades more gracefully
   than accuracy.
4. **Policy‑only sweeps with a frozen model**: Extend the label‑policy sweep
   with one additional policy between `default` and `early_warning` and plot
   accuracy/MAE against policy aggressiveness.

Once those are done, the empirical story should be complete enough to support a
results section framed around **decision stability, not model novelty**: ordinal
structure gives predictable behavior under policy shifts, dataset shifts, and
partial information.


