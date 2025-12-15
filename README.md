# Predictive Maintenance Survival Factory (CMAPSS Turbofan)

This repo is an end‑to‑end playground for predictive maintenance on NASA’s CMAPSS
turbofan engines. It combines three layers:

- **Survival analysis factory** for engine‑level time‑to‑failure modeling.
- **Ordinal and sequence models** for health state (Healthy / Warning / Distress).
- **Research manuscript** tying the experiments together.

The goal is to make it easy to:

- Reproduce survival experiments with a single YAML config per run.
- Sweep hyperparameters and model families in parallel on a laptop.
- Compare survival, health‑state, and sequence models side‑by‑side.

## What you can do with this repo

- **Run calibrated survival models on CMAPSS FD003**
  - Baselines: `lifelines` CoxPH, `pycox` LogisticHazard and DeepSurv‑style CoxPH.
  - Metrics: concordance index (discrimination), integrated Brier score (calibration).
  - Censoring and feature tiers are explicit and reproducible.

- **Explore health‑state models**
  - Map RUL into ordered health states (Healthy / Warning / Distress).
  - Train ordinal ensembles (mord + LightGBM) and sequence models (RF, LSTM) on CMAPSS.
  - Visualize stability and runtime across feature tiers.

- **Generate plots and a paper‑ready narrative**
  - Minimal, Tufte‑style plots for survival stability and runtime.
  - LaTeX manuscript that tells the full story using only documented results.

## Quick start

Clone the repo and create a virtual environment:

```bash
cd predictive_maintenance
python -m venv .venv
source .venv/bin/activate
pip install -e ".[coxph,pycox,ordinal,sequence,docs]"
```

Place the NASA CMAPSS dataset under `CMAPSS/` (train/test/RUL files for FD003).

### Run a single survival experiment

```bash
python -m pdm_survival_factory.cli run --config configs/fd003_tier1_no_censor_deepsurv.yaml
```

This trains a DeepSurv‑style CoxPH model on FD003 with Tier‑1 features and no
synthetic censoring, then writes metrics and a row to `results/results.parquet`.

### Run a sweep

```bash
python scripts/run_sweep.py configs/fd003_sweep.yaml
```

This:

- Expands one sweep config into many point configs (model family × tier × seed × hparams).
- Runs them in parallel with `joblib`.
- Logs each run to MLflow and to `results/sweeps/fd003_sweep/results.parquet`.

### Plot stability and runtime

After a sweep:

```bash
python code/plot_runtime.py
python code/plot_stability.py
```

These generate minimalist figures under `figures/` showing:

- Runtime vs feature tier per model.
- C‑index and IBS stability across tiers and model families.

### Health‑state and sequence models

To run the simple FD003 ordinal ensemble (mord + LightGBM):

```bash
python -c "from code.ordinal_models import run_fd003_ordinal_ensemble; print(run_fd003_ordinal_ensemble('CMAPSS'))"
```

To run the RF/LSTM distress experiments (requires TensorFlow):

```bash
python -c "from code.distress_sequence_models import load_fd001, run_lstm_experiment; df = load_fd001('CMAPSS'); print(run_lstm_experiment(df, ['sensor_9','sensor_14','sensor_4']))"
```

## Documentation and paper

- **HTML docs** (Sphinx):

  ```bash
  make docs
  ```

  Then open `docs/_build/html/index.html` in a browser.

- **Manuscript**:

  The LaTeX paper lives under `manuscript/` and can be built with your usual
  LaTeX toolchain. Structural checks are in `manuscript/checks/`.

## License and contact

Licensed under MIT.  
Author: Kyle T. Jones (`kyletjones@gmail.com`).
