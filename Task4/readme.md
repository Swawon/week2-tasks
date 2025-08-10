# Task 4 — Complex Data Munging & Statistical Modeling (Modular)

This folder implements a modular pipeline for cleaning, feature engineering, and modeling using the `diamonds` dataset.  
It includes polynomial features for regression, logistic classification, PCA, and saves all results/plots to `results/`.

## Files
- `utils.py` — helper functions: load, clean, engineer features, plotting, saving.
- `diamonds_analysis.py` — main script to run the full analysis.
- `requirements.txt` — required packages.

## How to run
1. Create & activate a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
