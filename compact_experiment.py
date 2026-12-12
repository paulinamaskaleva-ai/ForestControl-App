"""Reproduce the compact-height experiment from the original v2 optimization archive."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import retrain_pipeline as v2
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from atomic_io import atomic_dataframe_csv, atomic_joblib_dump
from diagnostics import paired_quarter_bootstrap
from optimize_v2 import TEST_SEEDS, evaluate_recall_policy, init_dir, recall90_threshold

ROOT = Path(__file__).resolve().parent
HEIGHT_PARAMETERS = {'estimator__n_estimators': 32, 'estimator__min_samples_leaf': 4}
METRICS = ['precision', 'recall', 'f1', 'false_positive_rate', 'average_precision']


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def fit_height(frames, mapping, reference):
    species, layers = v2.enrich(frames['stand'], frames['species'])
    rows, _ = v2.regression_sample(species, layers, 'height')
    part = rows.quarter.astype(str).map(mapping)
    train, selection, calibration = [
        rows[part.eq(name)] for name in ('regression_train', 'model_selection', 'interval_calibration')
    ]
    train_x = v2.regression_features(train, 'height')[0][reference['columns']]
    model = clone(reference['model']).set_params(**HEIGHT_PARAMETERS)
    start = time.perf_counter()
    model.fit(train_x, np.log1p(train.height))
    duration = time.perf_counter() - start
    bundle = {**reference, 'model': model, 'chosen_model': 'extra_trees_32',
              'selection_source': 'compact-height pilot on model_selection quarters'}
    prediction = v2.reg_predict(bundle, calibration)
    error = abs(np.log1p(calibration.height.to_numpy()) - np.log1p(prediction))
    level = min(1, np.ceil((len(error) + 1) * 0.9) / len(error))
    bundle['log_radius'] = float(np.quantile(error, level))
    base = v2.reg_predict(reference, selection)
    new = v2.reg_predict(bundle, selection)
    metrics = {
        'n_selection': len(selection),
        'reference_mae': mean_absolute_error(selection.height, base),
        'compact_mae': mean_absolute_error(selection.height, new),
        'reference_rmse': root_mean_squared_error(selection.height, base),
        'compact_rmse': root_mean_squared_error(selection.height, new),
        'training_seconds': duration,
    }
    return bundle, metrics


def fit_species_detector(frames, mapping, reference, models):
    kind = 'species'
    index = v2.KINDS.index(kind)
    train = v2.subset(frames, mapping, 'detector_train')
    valid = v2.subset(frames, mapping, 'threshold_validation')
    features, labels = [], []
    for wave in range(3):
        dirty, y, _ = v2.mutate(train, kind, seed=v2.SEED + 101 + 100 * index + wave, rate=0.15)
        x, _ = v2.detector_features(dirty, kind, models)
        features.append(x[reference['columns']])
        labels.append(y.is_anomaly.to_numpy())
    model = clone(reference['model'])
    model.fit(pd.concat(features, ignore_index=True), np.concatenate(labels))
    dirty, y, _ = v2.mutate(valid, kind, seed=v2.SEED + 501 + index, rate=0.15)
    x, _ = v2.detector_features(dirty, kind, models)
    score = model.predict_proba(x[reference['columns']])[:, 1]
    default, default_metrics = v2.choose_threshold(y.is_anomaly, score, max_fpr=0.01)
    recall, recall_metrics = recall90_threshold(y.is_anomaly, score)
    return {
        'model': model, 'columns': reference['columns'], 'kind': kind, 'threshold': default,
        'threshold_policies': {'v2': default, 'recall90': recall},
        'validation_policies': {'v2': default_metrics, 'recall90': recall_metrics},
        'selection_scope': 'Reference hyperparameters refit on detector_train; thresholds on threshold_validation.',
    }


def compare(reference, out, comparison, reference_summary, summary):
    old_reg = pd.DataFrame(reference_summary['regression_clean_test_metrics']).set_index('target')
    new_reg = pd.DataFrame(summary['regression_clean_test_metrics']).set_index('target')
    data = []
    for target in v2.TASKS:
        filename = f'results/test_{target}.csv'
        old = pd.read_csv(reference / filename)
        new = pd.read_csv(out / filename)
        np.testing.assert_array_equal(old.actual, new.actual)
        row = {'target': target, 'n': len(new)}
        for metric in ('mae', 'rmse', 'interval_coverage'):
            row[f'{metric}_v2'] = old_reg.loc[target, metric]
            row[f'{metric}_compact'] = new_reg.loc[target, metric]
        row['mae_delta_pct'] = 100 * (row['mae_compact'] / row['mae_v2'] - 1)
        data.append(row)
    atomic_dataframe_csv(pd.DataFrame(data), comparison / 'regression_comparison.csv', index=False)
    for seed in TEST_SEEDS:
        for kind in v2.KINDS:
            filename = f'{kind}_{seed}.csv'
            old = pd.read_csv(reference / 'labels' / filename)
            new = pd.read_csv(out / 'labels' / filename)
            columns = ['source_row', 'stand', 'is_anomaly', 'error_type']
            pd.testing.assert_frame_equal(old[columns], new[columns])
            assert sha256(reference / 'synthetic' / filename) == sha256(out / 'synthetic' / filename)
    rows = []
    for policy, key in [('v2', 'detection_metrics'), ('recall90', 'recall90_detection_metrics')]:
        for variant, result in [('v2_archive', reference_summary), ('compact', summary)]:
            table = pd.DataFrame(result[key])
            if policy == 'v2':
                table = table[table.component.eq('supervised_detector')]
            rows.append(table.assign(policy=policy, variant=variant))
    per_seed = pd.concat(rows, ignore_index=True)
    atomic_dataframe_csv(per_seed, comparison / 'detection_by_seed.csv', index=False)
    avg = per_seed.groupby(['policy', 'table', 'variant'], as_index=False)[METRICS].mean()
    atomic_dataframe_csv(avg, comparison / 'detection_comparison.csv', index=False)
    plot_detection(avg, out / 'plots')


def plot_detection(avg, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    for policy, path in [('v2', 'compact_comparison.png'), ('recall90', 'detection_recall90.png')]:
        data = avg[avg.policy.eq(policy)]
        fig, axes = plt.subplots(1, 3, figsize=(11, 4), layout='constrained', sharey=True)
        labels = {'stand': 'Выдел', 'species': 'Ярус', 'undergrowth': 'Подрост'}
        for kind, ax in zip(v2.KINDS, axes):
            values = data[data.table.eq(kind)].set_index('variant')
            x = np.arange(3)
            for variant, shift, label in [('v2_archive', -.18, 'v2 из архива'), ('compact', .18, 'Компактная')]:
                ax.bar(x + shift, values.loc[variant, ['precision', 'recall', 'f1']], .34, label=label)
            ax.set(title=labels[kind], xticks=x, xticklabels=['Precision', 'Recall', 'F1'], ylim=(0, 1.1))
        axes[0].legend(fontsize=8)
        fig.suptitle(f'Синтетический контроль · политика {policy}')
        fig.savefig(out / path, dpi=155)
        plt.close(fig)


def run(reference_project, out, comparison):
    reference_project, out, comparison = map(Path, (reference_project, out, comparison))
    for path in (out, comparison):
        if path.exists() and any(path.iterdir()):
            raise ValueError(f'Нужна пустая папка результата: {path}')
    reference = reference_project / 'benchmark'
    mapping = read_json(ROOT / 'partitions.json')
    if mapping != read_json(reference_project / 'partitions.json'):
        raise ValueError('Разбиение по кварталам отличается от исходного архива.')
    frames, manifest = v2.load_inputs(ROOT / 'data/original_csv')
    if {'files': manifest} != read_json(reference_project / 'source_manifest.json'):
        raise ValueError('Исходные CSV отличаются от данных эксперимента v2.')
    out = init_dir(out)
    comparison.mkdir(parents=True, exist_ok=True)
    v2.save_json(comparison / 'protocol.json', {
        'height_parameters': HEIGHT_PARAMETERS, 'target_transform': 'log1p',
        'refit_regressors': ['height'], 'refit_detectors': ['species'],
        'test_seeds': TEST_SEEDS, 'test_corruption_rate': 0.15,
        'control_previously_used_for_reference_report': True,
        'selection_after_control': False,
    })
    for p in (reference / 'models').glob('*.joblib'):
        shutil.copy2(p, out / 'models' / p.name)
    models = {t: joblib.load(out / 'models' / f'{t}.joblib') for t in v2.TASKS}
    detectors = {k: joblib.load(out / 'models' / f'detector_{k}.joblib') for k in v2.KINDS}
    print('FIT COMPACT HEIGHT', flush=True)
    models['height'], selection = fit_height(frames, mapping, models['height'])
    atomic_joblib_dump(models['height'], out / 'models/height.joblib', compress=3)
    print('FIT SPECIES DETECTOR', flush=True)
    detectors['species'] = fit_species_detector(frames, mapping, detectors['species'], models)
    atomic_joblib_dump(detectors['species'], out / 'models/detector_species.joblib', compress=3)
    v2.save_json(out / 'results/compact_height_selection.json', selection)
    v2.save_json(out / 'results/species_thresholds.json', {
        k: detectors['species'][k] for k in ('threshold_policies', 'validation_policies')
    })
    hashes = {p.name: sha256(p) for p in sorted((out / 'models').glob('*.joblib'))}
    v2.save_json(comparison / 'model_hashes_before_control.json', hashes)
    print('EVALUATE FROZEN MODELS', flush=True)
    detection, regression, recovery = v2.evaluate(frames, mapping, models, detectors, out)
    recall = evaluate_recall_policy(frames, mapping, models, detectors, out)
    summary = dict(
        version='2.1 compact experiment',
        regression_clean_test_metrics=regression, detection_metrics=detection,
        recall90_detection_metrics=recall, reconstruction=recovery,
        thresholds_fixed_before_test=True, final_refit_on_control=False,
        metrics_scope_ru='Повторная проверка на контрольных кварталах v2. Метрики детекторов рассчитаны на искусственных искажениях.',
    )
    v2.save_json(out / 'results/summary.json', summary)
    shutil.copy2(reference / 'results/training_history.csv', out / 'results/training_history.csv')
    v2.plot_results(out)
    reference_summary = read_json(reference / 'results/summary.json')
    compare(reference, out, comparison, reference_summary, summary)
    paired_quarter_bootstrap(frames, mapping, reference, out, comparison)
    assert hashes == {p.name: sha256(p) for p in sorted((out / 'models').glob('*.joblib'))}
    print('PAIRED CONTROL COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-project', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--comparison', required=True)
    args = parser.parse_args()
    run(args.reference_project, args.out, args.comparison)
