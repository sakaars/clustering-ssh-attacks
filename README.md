# Clustering SSH Attacks

A scalable machine learning pipeline in Python using Scikit-Learn `KMeans`, `Pandas`, and `NumPy` to cluster SSH attack patterns from large network packet datasets.

## Features
- **Synthetic & Real Dataset Support:** Generates realistic SSH packet telemetry (packet rate, failed auth ratio, payload size, session duration, port scan entropy) or loads CSV logs.
- **Optimized Feature Pipeline:** Vectorized `NumPy`/`Pandas` preprocessing with `StandardScaler` normalization.
- **KMeans Clustering:** Configurable cluster count with inertia and silhouette score evaluation.
- **CLI & Tests:** Clean command-line interface and `pytest` suite.

## Quick Start
```bash
pip install -r requirements.txt
python -m src.pipeline --samples 5000 --clusters 4
pytest -v
```
