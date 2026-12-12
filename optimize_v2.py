"""Paired v2 baseline vs tuned experiment. Frozen quarters, corruptions and objectives.
python optimize_v2.py --data /path/to/three_csv --out comparison
No final refit on control. Saved deployment weights are the actual evaluated weights.
"""
from __future__ import annotations
from atomic_io import atomic_dataframe_csv, atomic_joblib_dump, atomic_json
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, hashlib, json, time, shutil
from pathlib import Path
import joblib, numpy as np, pandas as pd
from scipy.stats import loguniform
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.metrics import mean_absolute_error, average_precision_score
import retrain_pipeline as v2
EXPERIMENT_SEED = 20261104
TEST_SEEDS = [1701, 2903, 4099]

def init_dir(path):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for name in ['models', 'results', 'labels', 'synthetic', 'plots', 'prepared']:
        (path / name).mkdir(exist_ok=True)
    return path

def search_regressors(frames, mapping, baseline, out, iterations):
    sp, lay = v2.enrich(frames['stand'], frames['species'])
    result = {}
    selection = []
    for target in v2.TASKS:
        print('OPTIMIZE REGRESSION', target, flush=True)
        reference = baseline[target]
        d, _ = v2.regression_sample(sp, lay, target)
        part = d.quarter.astype(str).map(mapping)
        train = d[part.eq('regression_train')]
        sel = d[part.eq('model_selection')]
        cal = d[part.eq('interval_calibration')]
        nums = reference['numeric_features']
        columns = reference['columns']
        x = v2.regression_features(train, target)[0][columns]
        xs = v2.regression_features(sel, target)[0][columns]
        families = []
        for name, est in [('hist_gradient', HistGradientBoostingRegressor(loss='absolute_error', early_stopping=False, random_state=v2.SEED)), ('extra_trees', ExtraTreesRegressor(random_state=v2.SEED, n_jobs=2))]:
            for transform in ['log1p', 'identity']:
                pipe = Pipeline([('preparation', v2.preprocessor(nums)), ('estimator', est)])
                family = {'regressor': [pipe], 'func': [np.log1p if transform == 'log1p' else None], 'inverse_func': [np.expm1 if transform == 'log1p' else None]}
                if name == 'hist_gradient':
                    family.update({'regressor__estimator__learning_rate': loguniform(0.025, 0.16), 'regressor__estimator__max_iter': [120, 200, 300, 450], 'regressor__estimator__max_leaf_nodes': [15, 31, 47], 'regressor__estimator__min_samples_leaf': [15, 30, 60, 100], 'regressor__estimator__l2_regularization': loguniform(0.1, 50)})
                else:
                    family.update({'regressor__estimator__n_estimators': [80, 120, 180], 'regressor__estimator__min_samples_leaf': [4, 8, 16], 'regressor__estimator__max_features': [0.6, 0.8, 1.0], 'regressor__estimator__max_depth': [16, 24, None]})
                families.append(family)
        estimator = TransformedTargetRegressor(check_inverse=False)
        search = RandomizedSearchCV(estimator, families, n_iter=iterations, scoring='neg_mean_absolute_error', cv=GroupKFold(3), n_jobs=1, random_state=EXPERIMENT_SEED, refit=True, error_score='raise')
        search.fit(x, train[target], groups=train.quarter.astype(str))
        atomic_dataframe_csv(pd.DataFrame(search.cv_results_), out / 'results' / f'search_{target}.csv', index=False)
        candidate = search.best_estimator_
        candidate_pred = np.maximum(0, candidate.predict(xs))
        candidate_mae = float(mean_absolute_error(sel[target], candidate_pred))
        reference_mae = float(mean_absolute_error(sel[target], v2.reg_predict(reference, sel)))
        choose_candidate = candidate_mae < reference_mae
        if choose_candidate:
            model = candidate.regressor_
            transform = 'identity' if candidate.func is None else 'log1p'
            family = type(model['estimator']).__name__
        else:
            model = reference['model']
            transform = reference.get('target_transform', 'log1p')
            family = reference['chosen_model']
        bundle = {**reference, 'model': model, 'target_transform': transform, 'chosen_model': family, 'selection_source': 'model_selection quarters only', 'baseline_selection_mae': reference_mae, 'searched_selection_mae': candidate_mae, 'selected_searched_model': choose_candidate, 'search_cv_mae': float(-search.best_score_), 'search_iterations': iterations}
        prediction = v2.reg_predict(bundle, cal)
        residual = abs(np.log1p(cal[target].to_numpy()) - np.log1p(prediction))
        bundle['log_radius'] = float(np.quantile(residual, min(1, np.ceil((len(cal) + 1) * 0.9) / len(cal)), method='higher'))
        atomic_joblib_dump(bundle, out / 'models' / f'{target}.joblib', compress=3)
        result[target] = bundle
        row = dict(target=target, selected_family=family, target_transform=transform, baseline_selection_mae=reference_mae, searched_selection_mae=candidate_mae, selected_searched_model=choose_candidate, search_cv_mae=float(-search.best_score_), training_rows=len(train), selection_rows=len(sel), calibration_rows=len(cal))
        selection.append(row)
        print(' SELECTED', row, flush=True)
    atomic_dataframe_csv(pd.DataFrame(selection), out / 'results/regression_selection.csv', index=False)
    return (result, selection)

def recall90_threshold(y, score):
    choices = []
    for t in np.unique(np.r_[0, np.quantile(score, np.linspace(0, 1, 1001)), 1.0000001]):
        m = v2.binary_metrics(y, score >= t)
        if m['precision'] >= 0.9 and m['false_positive_rate'] <= 0.02:
            choices.append((m['recall'], m['precision'], float(t), m))
    if not choices:
        return (1.0000001, dict(**v2.binary_metrics(y, np.zeros(len(y), dtype=bool)), feasible=False))
    _, _, t, m = max(choices, key=lambda z: (z[0], z[1], z[2]))
    return (t, {**m, 'feasible': True})

def train_detectors(frames, mapping, baseline_detectors, regressors, out, iterations):
    training = v2.subset(frames, mapping, 'detector_train')
    validation = v2.subset(frames, mapping, 'threshold_validation')
    models = {}
    selection = []
    for k, kind in enumerate(v2.KINDS):
        print('OPTIMIZE DETECTOR', kind, flush=True)
        features = []
        ys = []
        groups = []
        for wave in range(3):
            dirty, labels, events = v2.mutate(training, kind, seed=v2.SEED + 101 + 100 * k + wave, rate=0.15)
            x, cats = v2.detector_features(dirty, kind, regressors)
            features.append(x)
            ys.append(labels.is_anomaly.to_numpy())
            groups.append(dirty[kind].quarter.astype(str).to_numpy())
        x = pd.concat(features, ignore_index=True)
        y = np.concatenate(ys)
        group = np.concatenate(groups)
        nums = [c for c in x if c not in cats]
        dirty, labels, events = v2.mutate(validation, kind, seed=v2.SEED + 501 + k, rate=0.15)
        xv, _ = v2.detector_features(dirty, kind, regressors)
        yv = labels.is_anomaly.to_numpy()
        pipe = Pipeline([('preparation', v2.preprocessor(nums, cats)), ('estimator', HistGradientBoostingClassifier(early_stopping=False, random_state=v2.SEED))])
        params = {'estimator__max_iter': [120, 220, 340], 'estimator__learning_rate': loguniform(0.025, 0.16), 'estimator__max_leaf_nodes': [7, 15, 31, 47], 'estimator__min_samples_leaf': [20, 40, 80], 'estimator__l2_regularization': loguniform(0.1, 50), 'estimator__class_weight': [None, 'balanced']}
        search = RandomizedSearchCV(pipe, params, n_iter=iterations, scoring='average_precision', cv=GroupKFold(3), n_jobs=1, random_state=EXPERIMENT_SEED, refit=True, error_score='raise')
        search.fit(x, y, groups=group)
        atomic_dataframe_csv(pd.DataFrame(search.cv_results_), out / 'results' / f'search_detector_{kind}.csv', index=False)
        reference = clone(baseline_detectors[kind]['model'])
        reference_cv = float(np.mean(cross_val_score(reference, x, y, groups=group, cv=GroupKFold(3), scoring='average_precision', n_jobs=1, error_score='raise')))
        if search.best_score_ > reference_cv:
            model = search.best_estimator_
            picked = 'searched'
        else:
            model = reference.fit(x, y)
            picked = 'reference_params_on_optimized_features'
        score = model.predict_proba(xv)[:, 1]
        original_cut, original_met = v2.choose_threshold(yv, score, max_fpr=0.01)
        recall_cut, recall_met = recall90_threshold(yv, score)
        bundle = dict(model=model, columns=list(x), kind=kind, threshold=original_cut, threshold_policies={'v2': original_cut, 'recall90': recall_cut}, validation_policies={'v2': original_met, 'recall90': recall_met}, selected_candidate=picked, search_cv_average_precision=float(search.best_score_), reference_cv_average_precision=reference_cv, validation_average_precision=float(average_precision_score(yv, score)), selection_scope='CV on detector_train quarters; thresholds only threshold_validation quarters')
        atomic_joblib_dump(bundle, out / 'models' / f'detector_{kind}.joblib', compress=3)
        models[kind] = bundle
        row = {key: value for key, value in bundle.items() if key not in ['model', 'columns']}
        selection.append(row)
        print(' SELECTED', row, flush=True)
    v2.save_json(out / 'results/detector_selection.json', selection)
    return (models, selection)

def evaluate_recall_policy(frames, mapping, regressors, detectors, out):
    test = v2.subset(frames, mapping, 'test')
    records = []
    types = []
    for seed in TEST_SEEDS:
        for kind in v2.KINDS:
            dirty, labels, events = v2.mutate(test, kind, seed=v2.SEED + seed, rate=0.15, unseen=True)
            x, _ = v2.detector_features(dirty, kind, regressors)
            b = detectors[kind]
            scores = b['model'].predict_proba(x[b['columns']])[:, 1]
            flags = scores >= b['threshold_policies']['recall90']
            records.append(dict(seed=seed, table=kind, component='optimized_recall90', **v2.binary_metrics(labels.is_anomaly.to_numpy(), flags, scores)))
            labels['score'] = scores
            labels['flag'] = flags
            atomic_dataframe_csv(labels, out / 'labels' / f'{kind}_{seed}_recall90.csv', index=False)
            for et, g in labels[labels.is_anomaly.eq(1)].groupby('error_type'):
                types.append(dict(seed=seed, table=kind, error_type=et, n=len(g), recall=float(g.flag.mean())))
    atomic_dataframe_csv(pd.DataFrame(records), out / 'results/detection_recall90.csv', index=False)
    atomic_dataframe_csv(pd.DataFrame(types), out / 'results/recall_by_error_type_recall90.csv', index=False)
    return records

def paired_comparison(base, opt, out):
    records = []
    for t in v2.TASKS:
        a = pd.read_csv(base / 'results' / f'test_{t}.csv')
        b = pd.read_csv(opt / 'results' / f'test_{t}.csv')
        np.testing.assert_array_equal(a.actual, b.actual)
        ae = abs(a.actual - a.prediction)
        be = abs(b.actual - b.prediction)
        records.append(dict(target=t, n=len(a), baseline_mae=float(ae.mean()), optimized_mae=float(be.mean()), mae_change_percent=float((be.mean() / ae.mean() - 1) * 100), baseline_rmse=float(np.sqrt(np.mean((a.actual - a.prediction) ** 2))), optimized_rmse=float(np.sqrt(np.mean((b.actual - b.prediction) ** 2)))))
    atomic_dataframe_csv(pd.DataFrame(records), out / 'regression_comparison.csv', index=False)
    detection = []
    for name, path in [('baseline_v2', base / 'results/detection_metrics.csv'), ('optimized_v2_policy', opt / 'results/detection_metrics.csv'), ('optimized_recall90', opt / 'results/detection_recall90.csv')]:
        d = pd.read_csv(path)
        if 'component' in d and name != 'optimized_recall90':
            d = d[d.component.eq('supervised_detector')]
        d['variant'] = name
        detection.append(d)
    d = pd.concat(detection, ignore_index=True)
    atomic_dataframe_csv(d, out / 'detection_all_seeds.csv', index=False)
    atomic_dataframe_csv(d.groupby(['variant', 'table'])[['precision', 'recall', 'f1', 'false_positive_rate', 'average_precision']].mean(), out / 'detection_comparison.csv')
    checks = {}
    for seed in TEST_SEEDS:
        for kind in v2.KINDS:
            a = pd.read_csv(base / 'labels' / f'{kind}_{seed}.csv')
            b = pd.read_csv(opt / 'labels' / f'{kind}_{seed}.csv')
            for col in ['source_row', 'stand', 'is_anomaly', 'error_type']:
                np.testing.assert_array_equal(a[col].fillna('').to_numpy(), b[col].fillna('').to_numpy())
            f = Path('synthetic') / f'{kind}_{seed}.csv'
            ha = hashlib.sha256((base / f).read_bytes()).hexdigest()
            hb = hashlib.sha256((opt / f).read_bytes()).hexdigest()
            assert ha == hb
            checks[str(f)] = ha
    v2.save_json(out / 'identical_test_checksums.json', checks)

def plots(base, opt, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r = pd.read_csv(out / 'regression_comparison.csv')
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), layout='constrained')
    for ax, (_, row) in zip(axes, r.iterrows()):
        bars = ax.bar(['v2', 'Tuned'], [row.baseline_mae, row.optimized_mae], color=['#64748b', '#267451'])
        ax.bar_label(bars, fmt='%.2f')
        ax.set(title=row.target, ylabel='MAE')
        ax.set_ylim(0, max(row.baseline_mae, row.optimized_mae) * 1.2)
    fig.savefig(out / 'regression_comparison.png', dpi=170)
    plt.close(fig)
    d = pd.read_csv(out / 'detection_comparison.csv')
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    names = ['baseline_v2', 'optimized_v2_policy', 'optimized_recall90']
    for ax, kind in zip(axes, v2.KINDS):
        z = d[d.table.eq(kind)].set_index('variant').loc[names]
        x = np.arange(3)
        for j, col in enumerate(['precision', 'recall', 'f1']):
            ax.bar(x + (j - 1) * 0.25, z[col], 0.24, label=col)
        ax.set(title=kind, xticks=x, xticklabels=['v2', 'Tuned', 'Recall90'], ylim=(0, 1.12))
        ax.legend(fontsize=8)
    fig.savefig(out / 'detection_comparison.png', dpi=170)
    plt.close(fig)
    merged = []
    for name, path in [('baseline', base / 'results/recall_by_error_type.csv'), ('tuned', opt / 'results/recall_by_error_type.csv'), ('recall90', opt / 'results/recall_by_error_type_recall90.csv')]:
        z = pd.read_csv(path)
        z['variant'] = name
        merged.append(z)
    z = pd.concat(merged, ignore_index=True)
    atomic_dataframe_csv(z, out / 'recall_by_error_type_all.csv', index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), layout='constrained')
    for ax, kind in zip(axes, v2.KINDS):
        q = z[z.table.eq(kind)].groupby(['variant', 'error_type']).recall.mean().unstack(0)
        q.plot.barh(ax=ax)
        ax.set(title=kind, xlim=(0, 1), xlabel='Recall')
        ax.tick_params(axis='y', labelsize=6)
        ax.legend(fontsize=7)
    fig.savefig(out / 'error_types.png', dpi=160)
    plt.close(fig)

def run(data, out, reg_trials=16, det_trials=10):
    start = time.time()
    out = Path(out).resolve()
    data = Path(data).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Нужна пустая папка результата.')
    out.mkdir(parents=True, exist_ok=True)
    base = init_dir(out / 'baseline')
    opt = init_dir(out / 'optimized')
    compare = out / 'comparison'
    compare.mkdir()
    if data.is_file():
        from workbook_engine import read_inventory
        frames, manifest, warnings = read_inventory(data)
        for d in frames.values():
            d['dataset'] = 'main'
        provenance = dict(workbook=data.name, sha256=hashlib.sha256(data.read_bytes()).hexdigest(), sheets=manifest, warnings=warnings)
    else:
        frames, manifest = v2.load_inputs(data)
        frames = {k: frames[k] for k in v2.KINDS}
        provenance = dict(files=manifest)
    mapping = v2.partition_data(frames['stand'], seed=EXPERIMENT_SEED)
    v2.save_json(out / 'partitions.json', mapping)
    protocol = dict(experiment_seed=EXPERIMENT_SEED, original_v2_estimator_seed=v2.SEED, regression_random_search_trials=reg_trials, detector_random_search_trials=det_trials, cv_folds=3, regression_objective='Raw-unit MAE, CV within regression_train; baseline fallback selected only on model_selection', detector_objective='Average Precision, grouped CV only detector_train', threshold_policies={'v2': 'Max F0.5 with validation FPR <=1%', 'recall90': 'Max Recall with validation Precision >=90% and FPR <=2%; infeasible means abstention'}, test_seeds=TEST_SEEDS, test_corruption_rate=0.15, partition_fractions=v2.FRACTIONS, final_refit_on_test=False, all_test_metrics_computed_after_selection_freeze=True, originals_correct_by_user_assumption=True)
    v2.save_json(out / 'protocol_frozen_before_fit.json', protocol)
    v2.save_json(out / 'source_manifest.json', provenance)
    print('FROZEN PROTOCOL', protocol, flush=True)
    print('TRAIN BASELINE V2', flush=True)
    baseline_regs, _ = v2.train_regressions(frames, mapping, base)
    baseline_detectors, _ = v2.train_detectors(frames, mapping, baseline_regs, base)
    print('TUNE V2', flush=True)
    regs, reg_selection = search_regressors(frames, mapping, baseline_regs, opt, reg_trials)
    detectors, det_selection = train_detectors(frames, mapping, baseline_detectors, regs, opt, det_trials)
    sp, _ = v2.enrich(frames['stand'], frames['species'])
    x = v2.feature_frame(sp, ['age', 'height', 'diameter', 'fullness', 'share'])
    part = sp.quarter.astype(str).map(mapping)
    from sklearn.ensemble import IsolationForest
    iso = Pipeline([('preparation', v2.preprocessor(['age', 'height', 'diameter', 'fullness', 'share'])), ('estimator', IsolationForest(n_estimators=200, max_samples=2048, random_state=v2.SEED, n_jobs=2))])
    iso.fit(x[part.eq('regression_train')])
    cutoff = float(np.quantile(-iso.score_samples(x[part.eq('interval_calibration')]), 0.995))
    atomic_joblib_dump(dict(model=iso, cutoff=cutoff, features=['age', 'height', 'diameter', 'fullness', 'share']), base / 'models/isolation.joblib', compress=3)
    shutil.copy2(base / 'models/isolation.joblib', opt / 'models/isolation.joblib')
    from diagnostics import tuned_history
    tuned_history(frames, mapping, regs, opt)
    frozen = {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest() for folder in [base / 'models', opt / 'models'] for p in folder.glob('*.joblib')}
    v2.save_json(out / 'model_hashes_before_test.json', frozen)
    print('OPEN FINAL CONTROL AFTER FREEZE', flush=True)
    for name, path, models, dets in [('baseline', base, baseline_regs, baseline_detectors), ('optimized', opt, regs, detectors)]:
        detection, regression, recovery = v2.evaluate(frames, mapping, models, dets, path)
        extras, joint = v2.additional_evaluation(frames, mapping, models, dets, path)
        summary = dict(version='v2 paired optimization ' + name, seed=EXPERIMENT_SEED, regression_clean_test_metrics=regression, detection_metrics=detection, reconstruction=recovery, isolation_auxiliary_metrics=extras, joint_three_table_stress=joint, source_manifest=provenance, thresholds_fixed_before_test=True, models_evaluated_are_saved_weights=True, final_refit_on_control=False, metrics_scope='Paired control on common new frozen quarters and identical synthetic corruptions. Real-world accuracy is not established.')
        if name == 'optimized':
            summary['recall90_detection_metrics'] = evaluate_recall_policy(frames, mapping, models, dets, path)
        v2.save_json(path / 'results/summary.json', summary)
        v2.plot_results(path)
    for name, sha in frozen.items():
        assert hashlib.sha256((out / name).read_bytes()).hexdigest() == sha
    paired_comparison(base, opt, compare)
    plots(base, opt, compare)
    from diagnostics import paired_quarter_bootstrap
    paired_quarter_bootstrap(frames, mapping, base, opt, compare)
    if data.is_file():
        assert hashlib.sha256(data.read_bytes()).hexdigest() == provenance['sha256']
    else:
        for item in manifest:
            assert hashlib.sha256((data / item['file']).read_bytes()).hexdigest() == item['sha256']
    v2.save_json(out / 'experiment_completed.json', dict(seconds=time.time() - start, models_unchanged_during_control=True, source_unchanged=True, regression_selection=reg_selection, detector_selection=det_selection))
    print('PAIRED EXPERIMENT COMPLETE', time.time() - start, flush=True)
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--reg-trials', type=int, default=16)
    p.add_argument('--det-trials', type=int, default=10)
    a = p.parse_args()
    run(a.data, a.out, a.reg_trials, a.det_trials)
