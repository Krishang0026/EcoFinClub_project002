"""Evaluate the held-out predictions. Run after research.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

root = Path(__file__).parent
p = pd.read_csv(root / 'results/test_predictions.csv')
rng = np.random.default_rng(42)
samples = []
for _ in range(2000):
    q = p.iloc[rng.integers(0, len(p), len(p))]
    samples.append([roc_auc_score(q.target, q.xgboost), roc_auc_score(q.target, q.logistic), (q.simulated_payoff * (q.profit_approved.astype(int) - q.pd_approved.astype(int))).sum()])
a = np.asarray(samples)
summary = {'xgboost_auc_95_ci': np.quantile(a[:, 0], [.025, .975]).tolist(), 'auc_difference_95_ci': np.quantile(a[:, 0] - a[:, 1], [.025, .975]).tolist(), 'profit_difference_95_ci': np.quantile(a[:, 2], [.025, .975]).tolist(), 'bootstrap_note': 'Paired test-set resampling; excludes model and threshold training uncertainty.'}
bins = pd.qcut(p.xgboost, 10, duplicates='drop')
cal = p.groupby(bins, observed=True).agg(n=('target','size'), predicted=('xgboost','mean'), observed=('target','mean'))
cal.to_csv(root / 'results/calibration.csv')
(root / 'results/uncertainty.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps(summary, indent=2))
