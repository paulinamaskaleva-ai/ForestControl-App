"""Diagnostics only: no fitting, no threshold changes, no selection on final control."""
from atomic_io import atomic_dataframe_csv, atomic_joblib_dump, atomic_json
from pathlib import Path
import json
import joblib, numpy as np, pandas as pd
import retrain_pipeline as v2

def tuned_history(frames, mapping, models, out):
    sp, lay = v2.enrich(frames['stand'], frames['species'])
    records = []
    for target, b in models.items():
        estimator = b['model']['estimator']
        if not hasattr(estimator, 'staged_predict'):
            continue
        d, _ = v2.regression_sample(sp, lay, target)
        part = d.quarter.astype(str).map(mapping)
        for name in ['regression_train', 'model_selection']:
            sample = d[part.eq(name)].sample(min(int(part.eq(name).sum()), 5000), random_state=20261104)
            x = v2.regression_features(sample, target)[0][b['columns']]
            transformed = b['model']['preparation'].transform(x)
            for step, pred in enumerate(estimator.staged_predict(transformed), 1):
                if b.get('target_transform', 'log1p') == 'log1p':
                    pred = np.expm1(pred)
                records.append(dict(target=target, partition=name, iteration=step, mae=float(np.mean(abs(sample[target].to_numpy() - np.maximum(0, pred))))))
    history = pd.DataFrame(records, columns=['target', 'partition', 'iteration', 'mae'])
    path = Path(out) / 'results/training_history.csv'
    temp = path.with_suffix('.tmp')
    atomic_dataframe_csv(history, temp, index=False)
    temp.replace(path)
    return history

def paired_quarter_bootstrap(frames, mapping, base, opt, out, repetitions=2000):
    test = v2.subset(frames, mapping, 'test')
    sp, lay = v2.enrich(test['stand'], test['species'])
    rows = []
    rng = np.random.default_rng(20261104)
    for target in v2.TASKS:
        d, _ = v2.regression_sample(sp, lay, target)
        a = pd.read_csv(Path(base) / 'results' / f'test_{target}.csv')
        b = pd.read_csv(Path(opt) / 'results' / f'test_{target}.csv')
        np.testing.assert_allclose(d[target].to_numpy(), a.actual.to_numpy(), rtol=0, atol=1e-10)
        z = pd.DataFrame({'quarter': d.quarter.astype(str).to_numpy(), 'delta': abs(b.actual - b.prediction) - abs(a.actual - a.prediction), 'n': 1})
        group = z.groupby('quarter')[['delta', 'n']].sum()
        indices = rng.integers(len(group), size=(repetitions, len(group)))
        draws = group.delta.to_numpy()[indices].sum(axis=1) / group.n.to_numpy()[indices].sum(axis=1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        rows.append(dict(target=target, optimized_minus_baseline_mae=float(z.delta.mean()), ci95_lower=float(lo), ci95_upper=float(hi), control_quarters=len(group), bootstrap_repetitions=repetitions))
        atomic_dataframe_csv(d[['source_row', 'stand', 'layer', 'quarter', target]], Path(out) / f'control_keys_{target}.csv', index=False)
    atomic_dataframe_csv(pd.DataFrame(rows), Path(out) / 'regression_paired_quarter_bootstrap.csv', index=False)
    return rows
