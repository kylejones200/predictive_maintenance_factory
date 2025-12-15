# Usage

## Installation

Create and activate a virtual environment, then install the package with
the desired extras:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[coxph,pycox,ordinal,sequence,docs]"
```

The `docs` extra is only needed if you want to build this documentation
locally.

## Running a single survival experiment

```bash
python -m pdm_survival_factory.cli run --config configs/fd003_tier1_no_censor_deepsurv.yaml
```

## Running a sweep

```bash
python scripts/run_sweep.py configs/fd003_sweep.yaml
```

This will expand the sweep spec, run each point configuration in
parallel, log metrics to MLflow, and merge results into a parquet under
`results/sweeps/`.


