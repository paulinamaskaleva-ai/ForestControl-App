"""Reproducible training/evaluation v2. No source file is overwritten.
python retrain_pipeline.py --data /path/to/three_csv --out experiment
All quartile/median/encoding fits use the explicit training partition only.
"""
from __future__ import annotations
from atomic_io import atomic_dataframe_csv, atomic_joblib_dump, atomic_json
import os
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse, hashlib, json, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor, ExtraTreesRegressor, HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, precision_recall_fscore_support, confusion_matrix, average_precision_score, roc_auc_score
from forest_model import load_inputs, prepare, feature_frame, CAT, TASKS, LIMITS
SEED = 20261102
PARTS = ['regression_train', 'model_selection', 'interval_calibration', 'detector_train', 'threshold_validation', 'test']
FRACTIONS = [0.45, 0.08, 0.07, 0.2, 0.1, 0.1]
FIELDS = {'stand': ['area', 'total_stock'], 'species': ['age', 'height', 'diameter', 'stock', 'fullness', 'share'], 'undergrowth': ['height', 'age', 'density', 'share']}
REQUIRED_NUMS = {t: list(v) for t, v in TASKS.items()}
KINDS = ['stand', 'species', 'undergrowth']

def save_json(path, obj):
    atomic_json(path,obj)


def partition_data(stands, seed=SEED):
    if stands.quarter.isna().any():
        raise ValueError('Нужны известные кварталы для независимого разделения.')
    quarters = np.array(sorted(stands.quarter.astype(str).unique()))
    if len(quarters) < 30:
        raise ValueError('Для шести независимых частей нужно не менее 30 кварталов.')
    rng = np.random.default_rng(seed)
    rng.shuffle(quarters)
    bounds = np.cumsum([0] + [int(len(quarters) * f) for f in FRACTIONS[:-1]] + [0])
    bounds[-1] = len(quarters)
    return {q: p for i, p in enumerate(PARTS) for q in quarters[bounds[i]:bounds[i + 1]]}

def subset(frames, mapping, part):
    return {k: d[d.quarter.astype(str).map(mapping).eq(part)].copy().reset_index(drop=True) for k, d in frames.items() if k in KINDS}

def enrich(stands, species):
    sp, lay = prepare(stands, species)
    keys = ['stand', 'layer']
    group = sp.groupby(keys, dropna=False, sort=False)
    for field in ['age', 'height', 'diameter']:
        val = pd.to_numeric(sp[field], errors='coerce').where(sp[field].between(0, LIMITS[field][1]))
        weights = pd.to_numeric(sp.share, errors='coerce').where(sp.share.between(0, 10)).fillna(0)
        weighted = (val * weights).groupby([sp.stand, sp.layer], dropna=False).sum(min_count=1)
        denom = weights.where(val.notna()).groupby([sp.stand, sp.layer], dropna=False).sum(min_count=1)
        agg = pd.DataFrame({f'weighted_{field}': weighted / denom.replace(0, np.nan), f'max_{field}': group[field].max()}).reset_index()
        lay = lay.merge(agg, on=keys, how='left', validate='one_to_one')
    lay['mixed'] = lay.species_count.gt(1).astype(float)
    return (sp, lay)

def regression_features(frame, target):
    nums = list(REQUIRED_NUMS[target])
    if target == 'stock':
        nums += ['weighted_age', 'weighted_height', 'weighted_diameter', 'max_age', 'max_height', 'max_diameter', 'mixed']
    return (feature_frame(frame, nums), nums)

def regression_sample(sp, lay, target):
    d = (lay if target == 'stock' else sp).copy()
    target_good = d[target].gt(0) & d[target].le(LIMITS[target][1])
    x, nums = regression_features(d, target)
    core = REQUIRED_NUMS[target]
    sparse = x[core].isna().mean(axis=1) > 0.5
    return (d.loc[target_good & ~sparse].copy(), dict(total=len(d), missing_or_invalid_target=int((~target_good).sum()), too_many_missing_predictors=int((target_good & sparse).sum()), retained=int((target_good & ~sparse).sum())))

def preprocessor(nums, cats=CAT):
    return ColumnTransformer([('categorical', Pipeline([('missing', SimpleImputer(strategy='constant', fill_value='__MISSING__', keep_empty_features=True)), ('encoding', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1, max_categories=128))]), list(cats)), ('numeric', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True), list(nums))], sparse_threshold=0)

def reg_predict(bundle, d):
    if len(d) == 0:
        return np.array([], dtype=float)
    x, _ = regression_features(d, bundle['target'])
    x = x[list(bundle['columns'])]
    prediction = bundle['model'].predict(x)
    return np.maximum(0, prediction if bundle.get('target_transform', 'log1p') == 'identity' else np.expm1(prediction))

def train_regressions(frames, mapping, out):
    sp, lay = enrich(frames['stand'], frames['species'])
    models = {}
    stats = []
    history = []
    preparation = []
    for target in TASKS:
        print('REGRESSION', target, flush=True)
        d, counts = regression_sample(sp, lay, target)
        part = d.quarter.astype(str).map(mapping)
        tr = d[part.eq('regression_train')]
        sel = d[part.eq('model_selection')]
        cal = d[part.eq('interval_calibration')]
        if min(map(len, [tr, sel, cal])) < 20:
            raise ValueError(f'Недостаточно данных для {target}')
        x, nums = regression_features(tr, target)
        dropped = [c for c in nums if x[c].isna().mean() > 0.95]
        nums = [c for c in nums if c not in dropped]
        columns = CAT + nums
        y = np.log1p(tr[target].to_numpy())
        x = x[columns]
        xs = regression_features(sel, target)[0][columns]
        candidates = {'hist_gradient': HistGradientBoostingRegressor(loss='absolute_error', max_iter=260, max_leaf_nodes=31, learning_rate=0.06, l2_regularization=8, min_samples_leaf=30, early_stopping=False, random_state=SEED), 'extra_trees': ExtraTreesRegressor(n_estimators=100, min_samples_leaf=6, max_features=0.9, max_depth=24, random_state=SEED, n_jobs=2)}
        fitted = {}
        selection = []
        for name, est in candidates.items():
            pipe = Pipeline([('preparation', preprocessor(nums)), ('estimator', est)])
            pipe.fit(x, y)
            pred = np.maximum(0, np.expm1(pipe.predict(xs)))
            error = float(mean_absolute_error(sel[target], pred))
            selection.append(dict(model=name, selection_mae=error))
            fitted[name] = pipe
            print(' candidate', name, error, flush=True)
        best = min(selection, key=lambda v: v['selection_mae'])['model']
        pipe = fitted[best]
        calx = regression_features(cal, target)[0][columns]
        cal_pred = pipe.predict(calx)
        residual = abs(np.log1p(cal[target].to_numpy()) - cal_pred)
        q = float(np.quantile(residual, min(1, np.ceil((len(cal) + 1) * 0.9) / len(cal)), method='higher'))
        numeric_medians = dict(zip(nums, map(float, pipe['preparation'].named_transformers_['numeric'].statistics_)))
        (out / 'prepared').mkdir(exist_ok=True)
        transformed = pipe['preparation'].transform(x)
        prepared = pd.DataFrame(transformed, columns=pipe['preparation'].get_feature_names_out())
        prepared['target_value'] = tr[target].to_numpy()
        prepared['original_source_row'] = tr.source_row.to_numpy()
        atomic_dataframe_csv(prepared, out / 'prepared' / f'{target}_train_features.csv.gz', index=False, compression='gzip')
        preparation.append(dict(target=target, counts=counts, train=len(tr), selection=len(sel), calibration=len(cal), dropped_over_95pct_missing=dropped, numeric_medians=numeric_medians, missing_predictor_fraction_limit=0.5))
        bundle = dict(target=target, model=pipe, columns=columns, numeric_features=nums, log_radius=q, species_support=tr.species.value_counts().to_dict(), selection=selection, chosen_model=best, median_baseline=float(tr[target].median()), training_quarters=sorted(tr.quarter.astype(str).unique()), calibration_quarters=sorted(cal.quarter.astype(str).unique()))
        models[target] = bundle
        atomic_joblib_dump(bundle, out / 'models' / f'{target}.joblib', compress=3)
        hgb = fitted['hist_gradient']
        transform = hgb['preparation']
        for name, z in [('regression_train', tr), ('model_selection', sel)]:
            z = z.sample(min(len(z), 12000), random_state=SEED)
            a = transform.transform(regression_features(z, target)[0][columns])
            for step, p in enumerate(hgb['estimator'].staged_predict(a), 1):
                history.append(dict(target=target, model='hist_gradient', partition=name, iteration=step, mae=float(mean_absolute_error(z[target], np.maximum(0, np.expm1(p))))))
        stats.append(dict(target=target, selected_model=best, selection=selection))
    atomic_dataframe_csv(pd.DataFrame(history), out / 'results/training_history.csv', index=False)
    save_json(out / 'results/preparation.json', preparation)
    return (models, stats)

def mutate(frames, kind, seed, rate=0.15, unseen=False):
    """New generator: variable scale, signed shifts, donor substitution, missingness.
    Only existing observed cells can become synthetic errors. Original nulls stay clean.
    Shared layer values are edited in every corresponding species row.
    """
    rng = np.random.default_rng(seed)
    dirty = {k: d.copy(deep=True) for k, d in frames.items()}
    d = dirty[kind]
    original = frames[kind]
    for col in FIELDS[kind]:
        d[col] = pd.to_numeric(d[col], errors='coerce').astype(float)
    labels = pd.DataFrame({'source_row': d.source_row, 'stand': d.stand, 'is_anomaly': 0, 'error_type': 'clean'})
    altered = set()
    events = []
    goal = max(1, round(len(d) * rate))
    modes = ['missing', 'negative', 'units', 'context_shift', 'donor']
    if unseen:
        modes += ['digit_transposition']
    for idx in rng.permutation(len(d)):
        if len(altered) >= goal:
            break
        if idx in altered:
            continue
        options = [(field, mode) for field in FIELDS[kind] for mode in modes]
        rng.shuffle(options)
        for field, mode in options:
            old = original.at[idx, field]
            if pd.isna(old) or not np.isfinite(float(old)) or float(old) <= 0:
                continue
            old = float(old)
            if mode == 'missing':
                new = np.nan
            elif mode == 'negative':
                new = -old * rng.uniform(0.5, 1.5)
            elif mode == 'units':
                new = old * float(rng.choice([0.01, 0.1, 100, 1000]))
            elif mode == 'context_shift':
                new = old * float(rng.uniform(0.35, 0.75) if rng.random() < 0.5 else rng.uniform(1.4, 2.2))
            elif mode == 'digit_transposition':
                text = str(max(10, int(round(old))))
                new = float(text[::-1])
                if new == old:
                    continue
            else:
                donor = original[field].dropna()
                donor = donor[donor.gt(0)]
                donor = donor[(donor - old).abs() > max(abs(old) * 0.25, 1)]
                if donor.empty:
                    continue
                new = float(donor.iloc[rng.integers(len(donor))])
            if kind == 'species' and field in ['stock', 'fullness']:
                mask = original.stand.eq(original.at[idx, 'stand']) & original.layer.eq(original.at[idx, 'layer'])
                ids = original.index[mask].tolist()
                if any((i in altered for i in ids)) or original.loc[ids, field].isna().any():
                    continue
            else:
                ids = [idx]
            for i in ids:
                d.at[i, field] = new
                altered.add(i)
                labels.at[i, 'is_anomaly'] = 1
                labels.at[i, 'error_type'] = field + ':' + mode
                events.append(dict(table=kind, source_row=int(d.at[i, 'source_row']), stand=d.at[i, 'stand'], layer=d.at[i, 'layer'] if 'layer' in d else None, field=field, mode=mode, original=float(original.at[i, field]), replacement=None if pd.isna(new) else float(new)))
            break
    assert len(altered) == int(labels.is_anomaly.sum())
    eq = original.eq(d) | original.isna() & d.isna()
    assert np.array_equal((~eq.all(axis=1)).to_numpy(), labels.is_anomaly.astype(bool).to_numpy())
    return (dirty, labels, pd.DataFrame(events))

def detector_features(frames, kind, regressors, *, enriched=None, predictions=None):
    st = frames['stand']
    sp, lay = enrich(st, frames['species']) if enriched is None else enriched
    under = frames['undergrowth']
    d = frames[kind]
    cats = ['region', 'species', 'layer', 'bonitet', 'site', 'forest_type', 'land_kind']
    if kind == 'species':
        base = sp.copy()
    elif kind == 'stand':
        base = st.copy()
    else:
        base = under.merge(st[['stand', 'bonitet', 'site', 'forest_type', 'land_kind']], on='stand', how='left', validate='many_to_one')
    base.index = d.index
    x = pd.DataFrame(index=d.index)
    for c in cats:
        x[c] = base[c].fillna('__MISSING__').astype(str) if c in base else '__MISSING__'
    for c in FIELDS[kind] + (['layer_height', 'species_stock', 'dominant'] if kind == 'species' else []):
        if c == 'dominant':
            x['is_dominant'] = base[c].eq('Y').astype(float)
            continue
        v = pd.to_numeric(base[c], errors='coerce')
        x[c] = v
        x[c + '_missing'] = v.isna().astype(float)
        x[c + '_negative'] = v.lt(0).astype(float)
        x[c + '_logabs'] = np.log1p(abs(v))
    total = lay.groupby('stand').stock.sum(min_count=1)
    stocks = d.stand.map(total)
    parent = st.set_index('stand')
    area = d.stand.map(parent.area)
    total_stock = d.stand.map(parent.total_stock)

    def ratio(a, b):
        return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    x['stock_area_ratio'] = ratio(total_stock, area * stocks)
    x['stock_area_log_mismatch'] = np.log1p(abs(total_stock)) - np.log1p(abs(area * stocks))
    x['n_layers'] = d.stand.map(lay.groupby('stand').size())
    if kind == 'species':
        for target in TASKS:
            src = lay if target == 'stock' else sp
            pred = reg_predict(regressors[target], src) if predictions is None else predictions[target]
            obs = src[target].to_numpy()
            resid = np.log1p(np.maximum(0, obs)) - np.log1p(pred)
            f = pd.DataFrame({'source_row': src.source_row, 'pred': pred, 'residual': resid})
            if target == 'stock':
                f = src[['stand', 'layer']].assign(pred=pred, residual=resid)
                aligned = d[['stand', 'layer']].merge(f, on=['stand', 'layer'], how='left', validate='many_to_one')
            else:
                aligned = f
            x[target + '_prediction'] = aligned.pred.to_numpy()
            x[target + '_residual'] = aligned.residual.to_numpy()
        sums = sp.groupby(['stand', 'layer'], dropna=False).share.sum(min_count=1).rename('_sum').reset_index()
        x['share_sum'] = d[['stand', 'layer']].merge(sums, on=['stand', 'layer'], how='left')['_sum'].to_numpy()
        x['height_layer_ratio'] = ratio(base.height, base.layer_height)
        x['diameter_height_ratio'] = ratio(base.diameter, base.height)
        x['fullness_height'] = base.fullness * base.height
        x['stock_fullness_height_ratio'] = ratio(base.stock, base.fullness * base.height)
    if kind == 'undergrowth':
        x['height_age_ratio'] = ratio(base.height, base.age)
        adult = lay.groupby('stand').height.max()
        x['undergrowth_adult_height_ratio'] = ratio(base.height, d.stand.map(adult))
        x['under_share_sum'] = d.stand.map(under.groupby('stand').share.sum(min_count=1))
    x = x.replace([np.inf, -np.inf], np.nan)
    return (x, cats)

def binary_metrics(y, p, score=None):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    pr, re, f1, _ = precision_recall_fscore_support(y, p, average='binary', zero_division=0)
    r = dict(n=len(y), positives=int(np.sum(y)), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), precision=float(pr), recall=float(re), f1=float(f1), false_positive_rate=float(fp / (fp + tn)) if fp + tn else 0.0)
    if score is not None:
        r.update(average_precision=float(average_precision_score(y, score)), roc_auc=float(roc_auc_score(y, score)))
    return r

def choose_threshold(y, score, max_fpr=0.01):
    best = None
    for t in np.unique(np.r_[0, np.quantile(score, np.linspace(0, 1, 601)), 1.00000001]):
        m = binary_metrics(y, score >= t)
        p, r = (m['precision'], m['recall'])
        objective = 1.25 * p * r / (0.25 * p + r) if p + r else 0
        if m['false_positive_rate'] <= max_fpr:
            key = (objective, m['recall'], m['precision'], float(t))
            if best is None or key > best[0]:
                best = (key, float(t), m)
    return (best[1], best[2])

def train_detectors(frames, mapping, regressors, out):
    training = subset(frames, mapping, 'detector_train')
    validation = subset(frames, mapping, 'threshold_validation')
    bundles = {}
    info = []
    for k, kind in enumerate(KINDS):
        print('DETECTOR', kind, flush=True)
        xs = []
        ys = []
        for wave in range(3):
            dirty, labels, events = mutate(training, kind, seed=SEED + 101 + 100 * k + wave, rate=0.15)
            x, cats = detector_features(dirty, kind, regressors)
            xs.append(x)
            ys.append(labels.is_anomaly.to_numpy())
        x = pd.concat(xs, ignore_index=True)
        y = np.concatenate(ys)
        dirty, labels, events = mutate(validation, kind, seed=SEED + 501 + k, rate=0.15)
        xv, _ = detector_features(dirty, kind, regressors)
        yv = labels.is_anomaly.to_numpy()
        nums = [c for c in x if c not in cats]
        selections = []
        fitted = {}
        for leaves in [15, 31]:
            pipe = Pipeline([('preparation', preprocessor(nums, cats)), ('estimator', HistGradientBoostingClassifier(max_iter=220, learning_rate=0.06, max_leaf_nodes=leaves, min_samples_leaf=40, l2_regularization=10, early_stopping=False, random_state=SEED))])
            pipe.fit(x, y)
            score = pipe.predict_proba(xv)[:, 1]
            threshold, met = choose_threshold(yv, score)
            p, r = (met['precision'], met['recall'])
            objective = 1.25 * p * r / (0.25 * p + r) if p + r else 0
            selections.append(dict(leaves=leaves, threshold=threshold, validation=met, objective=objective))
            fitted[leaves] = pipe
        chosen = max(selections, key=lambda v: v['objective'])
        bundle = dict(model=fitted[chosen['leaves']], columns=list(x), threshold=chosen['threshold'], kind=kind, selections=selections, training_rows=len(x), training_positive_rate=float(y.mean()), threshold_target='Max F0.5 with empirical validation FPR <= 1%; not a test or production guarantee.')
        bundles[kind] = bundle
        atomic_joblib_dump(bundle, out / 'models' / f'detector_{kind}.joblib', compress=3)
        atomic_dataframe_csv(labels, out / 'results' / f'{kind}_validation_labels.csv', index=False)
        info.append(dict(table=kind, **{k: v for k, v in bundle.items() if k not in ['model', 'columns']}))
        print(' chosen', chosen, flush=True)
    return (bundles, info)

def detect(frames, kind, models, detectors, *, enriched=None, predictions=None):
    if frames[kind].empty:
        return (np.array([], dtype=float), np.array([], dtype=bool))
    x, _ = detector_features(frames, kind, models, enriched=enriched, predictions=predictions)
    b = detectors[kind]
    score = b['model'].predict_proba(x[b['columns']])[:, 1]
    return (score, score >= b['threshold'])

def evaluate(frames, mapping, models, detectors, out):
    test = subset(frames, mapping, 'test')
    rows = []
    types = []
    recovery = []
    regmetrics = []
    sp, lay = enrich(test['stand'], test['species'])
    for target, b in models.items():
        d, counts = regression_sample(sp, lay, target)
        pred = reg_predict(b, d)
        actual = d[target].to_numpy()
        pl = np.log1p(pred)
        lo = np.maximum(0, np.expm1(pl - b['log_radius']))
        hi = np.expm1(pl + b['log_radius'])
        met = dict(target=target, mae=float(mean_absolute_error(actual, pred)), rmse=float(np.sqrt(mean_squared_error(actual, pred))), r2=float(r2_score(actual, pred)), median_baseline_mae=float(mean_absolute_error(actual, np.full(len(d), b['median_baseline']))), test=len(d), interval_coverage=float(np.mean((actual >= lo) & (actual <= hi))), chosen_model=b['chosen_model'], sample_counts=counts)
        regmetrics.append(met)
        atomic_dataframe_csv(pd.DataFrame({'actual': actual, 'prediction': pred, 'lower': lo, 'upper': hi}), out / 'results' / f'test_{target}.csv', index=False)
    for seed in [1701, 2903, 4099]:
        for kind in KINDS:
            print('TEST', seed, kind, flush=True)
            dirty, labels, events = mutate(test, kind, seed=SEED + seed, rate=0.15, unseen=True)
            score, flag = detect(dirty, kind, models, detectors)
            met = binary_metrics(labels.is_anomaly.to_numpy(), flag, score)
            rows.append(dict(seed=seed, table=kind, component='supervised_detector', **met))
            clean_score, clean_flag = detect(test, kind, models, detectors)
            rows.append(dict(seed=seed, table=kind, component='unchanged_reference', **binary_metrics(np.zeros(len(clean_flag)), clean_flag)))
            labels['score'] = score
            labels['flag'] = flag
            atomic_dataframe_csv(labels, out / 'labels' / f'{kind}_{seed}.csv', index=False)
            atomic_dataframe_csv(events, out / 'labels' / f'{kind}_{seed}_changes.csv', index=False)
            atomic_dataframe_csv(dirty[kind], out / 'synthetic' / f'{kind}_{seed}.csv', index=False, encoding='utf-8-sig')
            for error_type, g in labels[labels.is_anomaly.eq(1)].groupby('error_type'):
                types.append(dict(seed=seed, table=kind, error_type=error_type, n=len(g), recall=float(g.flag.mean())))
            if kind == 'species':
                ds, dl = enrich(dirty['stand'], dirty['species'])
                for target, b in models.items():
                    ev = events[events.field.eq(target)]
                    if ev.empty:
                        continue
                    src = dl if target == 'stock' else ds
                    pred = reg_predict(b, src)
                    if target == 'stock':
                        joined = ev.merge(dirty[kind][['source_row', 'stand', 'layer']], on=['source_row', 'stand'], how='left', suffixes=('', '_drop'))
                        joined = joined.merge(src[['stand', 'layer']].assign(prediction=pred), on=['stand', 'layer'], how='left').drop_duplicates(['stand', 'layer'])
                    else:
                        joined = ev.merge(pd.DataFrame({'source_row': src.source_row, 'prediction': pred}), on='source_row', validate='one_to_one')
                    good = joined.prediction.notna()
                    a = joined.loc[good, 'original']
                    p = joined.loc[good, 'prediction']
                    recovery.append(dict(seed=seed, target=target, n=len(joined), coverage=float(good.mean()), mae=float(mean_absolute_error(a, p)), rmse=float(np.sqrt(mean_squared_error(a, p))), r2=float(r2_score(a, p)) if len(a) > 1 else None))
    atomic_dataframe_csv(pd.DataFrame(rows), out / 'results/detection_metrics.csv', index=False)
    atomic_dataframe_csv(pd.DataFrame(types), out / 'results/recall_by_error_type.csv', index=False)
    atomic_dataframe_csv(pd.DataFrame(recovery), out / 'results/reconstruction_metrics.csv', index=False)
    return (rows, regmetrics, recovery)

def additional_evaluation(frames, mapping, models, detectors, out):
    test = subset(frames, mapping, 'test')
    iso = joblib.load(out / 'models/isolation.joblib')
    extras = []
    for seed in [1701, 2903, 4099]:
        dirty, labels, _ = mutate(test, 'species', seed=SEED + seed, rate=0.15, unseen=True)
        x = feature_frame(dirty['species'], iso['features'])
        eligible = x[['age', 'height', 'diameter']].notna().all(axis=1).to_numpy()
        scores = np.full(len(x), np.nan)
        scores[eligible] = -iso['model'].score_samples(x.loc[eligible])
        flag = np.zeros(len(x), dtype=bool)
        flag[eligible] = scores[eligible] > iso['cutoff']
        eligible_metrics = binary_metrics(labels.is_anomaly.to_numpy()[eligible], flag[eligible], scores[eligible])
        extras.append(dict(seed=seed, table='species', component='isolation_auxiliary', eligible_rows=int(eligible.sum()), eligible_coverage=float(eligible.mean()), average_precision_scored_subset=eligible_metrics['average_precision'], roc_auc_scored_subset=eligible_metrics['roc_auc'], **binary_metrics(labels.is_anomaly.to_numpy(), flag)))
    atomic_dataframe_csv(pd.DataFrame(extras), out / 'results/isolation_metrics.csv', index=False)
    joint = {}
    labels = {}
    for kind in test:
        dirty, lab, events = mutate(test, kind, seed=SEED + 7001, rate=0.15, unseen=True)
        joint[kind] = dirty[kind]
        labels[kind] = lab
    metrics = []
    for kind in test:
        score, flag = detect(joint, kind, models, detectors)
        lab = labels[kind]
        lab['score'] = score
        lab['flag'] = flag
        lab['excel_row'] = np.arange(len(lab)) + 2
        atomic_dataframe_csv(lab, out / 'labels' / f'joint_{kind}_7001.csv', index=False)
        metrics.append(dict(table=kind, component='joint_three_table_stress', **binary_metrics(lab.is_anomaly.to_numpy(), flag, score)))
    with pd.ExcelWriter(out / 'synthetic/test_joint_7001.xlsx', engine='openpyxl') as writer:
        for kind, name in [('stand', 'Выдела'), ('species', 'Яруса'), ('undergrowth', 'Подрост')]:
            joint[kind].drop(columns=['source_row', 'dataset'], errors='ignore').assign(original_source_row=joint[kind].source_row.to_numpy()).to_excel(writer, sheet_name=name, index=False)
    atomic_dataframe_csv(pd.DataFrame(metrics), out / 'results/joint_stress_metrics.csv', index=False)
    return (extras, metrics)

def plot_results(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    r = pd.read_csv(out / 'results/detection_metrics.csv')
    r = r[r.component.eq('supervised_detector')]
    agg = r.groupby('table')[['precision', 'recall', 'f1', 'false_positive_rate']].agg(['mean', 'min', 'max'])
    atomic_dataframe_csv(agg, out / 'results/metrics_aggregate.csv')
    fig, ax = plt.subplots(figsize=(9, 4.8), layout='constrained')
    x = np.arange(3)
    for i, c in enumerate(['precision', 'recall', 'f1']):
        a = agg.loc[KINDS, c]
        ax.bar(x + (i - 1) * 0.24, a['mean'], 0.23, label=c, yerr=[np.maximum(0, a['mean'] - a['min']), np.maximum(0, a['max'] - a['mean'])], capsize=3)
    ax.set(xticks=x, xticklabels=KINDS, ylim=(0, 1.1), title='Independent synthetic test: 3 seeds')
    ax.legend()
    fig.savefig(out / 'plots/detection.png', dpi=170)
    plt.close(fig)
    h = pd.read_csv(out / 'results/training_history.csv')
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout='constrained')
    for ax, target in zip(axes.flat, TASKS):
        history = h[h.target.eq(target)]
        if history.empty:
            ax.set(title=target)
            ax.text(0.5, 0.5, 'Extra Trees\nNo boosting curve', ha='center', va='center', transform=ax.transAxes)
            ax.set_axis_off()
            continue
        for part, g in history.groupby('partition'):
            ax.plot(g.iteration, g.mae, label=part)
        ax.set(title=target, xlabel='Boosting iteration', ylabel='MAE')
        ax.legend()
        ax.grid(alpha=0.2)
    fig.savefig(out / 'plots/training.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), layout='constrained')
    for ax, target in zip(axes.flat, TASKS):
        d = pd.read_csv(out / 'results' / f'test_{target}.csv')
        d = d.sample(min(4000, len(d)), random_state=42)
        ax.scatter(d.actual, d.prediction, s=5, alpha=0.25)
        limits = [0, max(d.actual.max(), d.prediction.max())]
        ax.plot(limits, limits, 'k--')
        ax.set(title=target, xlabel='Observed', ylabel='Predicted')
    fig.savefig(out / 'plots/regression.png', dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout='constrained')
    for ax, kind in zip(axes, KINDS):
        z = r[r.table.eq(kind)][['tn', 'fp', 'fn', 'tp']].sum()
        matrix = np.array([[z.tn, z.fp], [z.fn, z.tp]])
        ax.imshow(matrix, cmap='Blues')
        for (i, j), v in np.ndenumerate(matrix):
            ax.text(j, i, str(int(v)), ha='center', va='center')
        ax.set(title=kind, xticks=[0, 1], yticks=[0, 1], xlabel='Predicted', ylabel='Actual')
    fig.savefig(out / 'plots/confusion.png', dpi=170)
    plt.close(fig)

def run(data, out):
    start = time.time()
    out = Path(out).resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Укажите пустую папку результатов.')
    for sub in ['models', 'results', 'plots', 'labels', 'synthetic', 'prepared']:
        (out / sub).mkdir(parents=True, exist_ok=True)
    data = Path(data).resolve()
    is_workbook = data.is_file()
    if is_workbook:
        from workbook_engine import read_inventory
        frames, manifest, warnings = read_inventory(data)
        for d in frames.values():
            d['dataset'] = 'main'
        manifest = [dict(file=data.name, sha256=hashlib.sha256(data.read_bytes()).hexdigest(), sheets=manifest, warnings=warnings)]
    else:
        frames, manifest = load_inputs(data)
        frames = {k: frames[k] for k in KINDS}
    mapping = partition_data(frames['stand'])
    save_json(out / 'partitions.json', mapping)
    before = {m['file']: m['sha256'] for m in manifest}
    profile = []
    for k, d in frames.items():
        for col in d:
            profile.append(dict(table=k, column=col, rows=len(d), missing=int(d[col].isna().sum()), missing_fraction=float(d[col].isna().mean())))
    atomic_dataframe_csv(pd.DataFrame(profile), out / 'results/input_profile.csv', index=False)
    models, selection = train_regressions(frames, mapping, out)
    detectors, detectorinfo = train_detectors(frames, mapping, models, out)
    sp, _ = enrich(frames['stand'], frames['species'])
    x = feature_frame(sp, ['age', 'height', 'diameter', 'fullness', 'share'])
    part = sp.quarter.astype(str).map(mapping)
    nums = ['age', 'height', 'diameter', 'fullness', 'share']
    iso = Pipeline([('preparation', preprocessor(nums)), ('estimator', IsolationForest(n_estimators=200, max_samples=2048, random_state=SEED, n_jobs=2))])
    iso.fit(x[part.eq('regression_train')])
    cal = -iso.score_samples(x[part.eq('interval_calibration')])
    cut = float(np.quantile(cal, 0.995))
    atomic_joblib_dump(dict(model=iso, cutoff=cut, features=nums), out / 'models/isolation.joblib', compress=3)
    detection, regression, recovery = evaluate(frames, mapping, models, detectors, out)
    isolation_metrics, joint_metrics = additional_evaluation(frames, mapping, models, detectors, out)
    for filename, sha in before.items():
        assert hashlib.sha256((data if is_workbook else data / filename).read_bytes()).hexdigest() == sha
    summary = dict(version='2.0 actually retrained', seed=SEED, seconds=time.time() - start, source_manifest=manifest, partition_quarters=pd.Series(mapping).value_counts().to_dict(), regression_selection=selection, detector_selection=detectorinfo, regression_clean_test_metrics=regression, detection_metrics=detection, reconstruction=recovery, thresholds_fixed_before_test=True, source_files_unchanged=True, isolation_auxiliary_metrics=isolation_metrics, joint_three_table_stress=joint_metrics, limitations=['Originals treated as correct by user instruction, including existing missingness.', 'Detection metrics describe newly generated corruptions, not confirmed real forest errors.', 'Final test quarters never used to fit imputers, regressors, detectors, or thresholds.', 'Regressors are trained on separate quarters from classifier training; no in-sample regression residuals used as classifier training inputs.', 'Three seeds share test quarters: variation across seeds is not a confidence interval across independent forests.', 'Each test changes one table while the other tables stay original; simultaneous errors are separately evaluated in joint_stress_metrics.csv.', 'Digit transposition is held out from synthetic detector training; recall by error type is reported.', 'Threshold aims for <=1% false-positive rate on validation only; no guarantee on test or future inputs.', 'Row-level detection does not establish exact cell-level localization.'])
    save_json(out / 'results/summary.json', summary)
    plot_results(out)
    print('COMPLETE', time.time() - start, flush=True)
    return summary
if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    a = p.parse_args()
    run(a.data, a.out)
