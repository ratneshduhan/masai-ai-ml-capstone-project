# Swiggy Care Copilot

## Overview
A care system built on synthetic food-delivery data: data preparation, refund-risk model,
ticket classification, policy retrieval, a tool-using agent and an API. It does not use
real Swiggy or customer data.

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
On macOS, run `brew install libomp` before using XGBoost.

## How to reproduce
Run from the repository root, in this order:
```bash
python src/generate_data.py
python -m src.data
python -m src.features
python -m src.eda
python -m src.segments
python -m src.train
python -m src.evaluate
```

## Repository layout
- `data/raw/`: generator output, never edited
- `data/processed/`: derived files
- `notebooks/`: optional exploration
- `src/`: reusable code
- `models/`: saved models and registry
- `prompts/`: system prompt
- `docs/`: reports

## Versions used