Marketing Mix Modeling (MMM) POC — PepsiCo

This repository contains a complete, reproducible proof-of-concept for Marketing Mix Modeling (MMM) tailored to PepsiCo. It includes synthetic data generation, feature engineering with adstock and saturation, ridge regression modeling with time-aware validation, evaluation and contribution decomposition, plotting, and a lightweight budget optimization demo.

Project layout

```
MMM/
├─ config/
│  └─ config.yaml
├─ data/
│  ├─ raw/
│  │  └─ .gitkeep
│  └─ processed/
│     └─ .gitkeep
├─ notebooks/
│  └─ eda/
│     └─ 01_eda.ipynb
├─ outputs/
│  ├─ plots/
│  │  └─ .gitkeep
│  └─ reports/
│     └─ .gitkeep
├─ scripts/
│  └─ run_pipeline.py
├─ src/
│  ├─ __init__.py
│  ├─ config.py
│  ├─ data/
│  │  └─ generate_synthetic.py
│  ├─ features/
│  │  ├─ preprocess.py
│  │  └─ transformers.py
│  ├─ modeling/
│  │  ├─ evaluation.py
│  │  └─ model.py
│  ├─ optimization/
│  │  └─ budget_optimizer.py
│  └─ visualization/
│     └─ plots.py
├─ requirements.txt
└─ README.md
```

Quickstart

1) Create a virtual environment and install dependencies

```bash
python -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -r requirements.txt
```

2) Run the full pipeline (generate synthetic data, train model, evaluate, and plot)

```bash
.venv\Scripts\python scripts\run_pipeline.py
```

Key outputs

- outputs/plots: visuals for EDA, diagnostics, and contribution charts
- outputs/reports/interpretation.md: plain-English summary of results and insights
- data/raw and data/processed: generated synthetic data and engineered features

Notes

- The synthetic data is designed to be realistic for a weekly PepsiCo beverage category in the US, including base demand, seasonality, promotions, and multiple media channels.
- Adstock (geometric) and saturation (Hill) transforms are implemented and configurable per channel.
- Ridge regression with time-series cross-validation is used to stabilize coefficients and control multicollinearity.

