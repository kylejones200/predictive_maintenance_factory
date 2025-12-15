## Predictive Maintenance Survival Factory (CMAPSS Turbofan)

A small, reproducible harness for survival and health‑state modeling on NASA turbofan engines.

## What this is

This project is for people who want to run serious predictive‑maintenance experiments without building the whole stack from scratch. It gives you a ready‑made pipeline for modeling turbofan engine degradation using survival analysis, ordinal health states, and sequence models. You focus on questions and configs, not wiring.

Under the hood it handles data loading for the CMAPSS turbofan dataset, feature tiers, censoring policies, and common survival metrics. You describe a run with a small YAML file, and the factory trains the model, evaluates it, and drops a tidy row into a results table. A separate layer of helper code lets you explore ordered health states and sequence‑based distress detection using the same data.

If you are writing a paper, building a demo, or exploring maintenance policies, this repo is meant to be the “one folder” you can point at CMAPSS and keep reusing across ideas.

## Highlights

You get a reproducible survival experiment factory for CMAPSS FD003, plus companion examples for health‑state ensembles and sequence models, all geared toward comparing different modeling ideas on the same dataset with the same splits, metrics, and result tables.

## Quick start

```bash
pip install "git+https://github.com/kylejones200/predictive_maintenance_factory.git#egg=pdm-survival-factory[coxph,pycox,ordinal]"
```

```python
import pandas as pd

df = pd.read_parquet("results/results.parquet")
print(df[["model_name", "feature_tier", "c_index", "ibs"]].head())
```

```bash
python -m pdm_survival_factory.cli run --config configs/fd003_tier1_no_censor_deepsurv.yaml
```

## Examples

For an end‑to‑end survival sweep on FD003, see [`configs/fd003_sweep.yaml`](configs/fd003_sweep.yaml) together with [`scripts/run_sweep.py`](scripts/run_sweep.py).  
For a simple ordinal health‑state ensemble on FD003, see [`code/ordinal_models.py`](code/ordinal_models.py).

## Project status

This is a research‑grade project that has been exercised on the CMAPSS FD003 dataset and used to support a manuscript, but it is not a polished general‑purpose library. The core survival and ordinal paths are stable; sequence models and additional datasets may evolve as new ideas are tried.

## Roadmap

The next step is to add richer health‑state policies on top of the survival and ordinal outputs. After that, the focus will shift to comparing costs and lead times across models. Longer term, the factory may be extended to additional datasets beyond CMAPSS.

## Contributing

Contributions are welcome in the form of ideas, issues, or small pull requests that add experiments or improve clarity; please open an issue first to discuss what you have in mind.

## License

MIT, see [LICENSE](LICENSE).
