import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, classification_report, confusion_matrix
from modules.metadata import NUMERIC_FIELDS, CATEGORICAL_FIELDS
SEED = 42
# chunk flags and IDAT sizes
BASE_PNG = [
    'has_gama',
    'has_iccp',
    'has_sbit',
    'has_itxt',
    'has_exif',
    'has_phys',
    'Max',
    'Total IDAT chunks',
    'Average size',
]
META_NUMERIC = NUMERIC_FIELDS
META_CATEGORICAL = CATEGORICAL_FIELDS
ENCODING_NUMERIC = [
    'bit_depth',
    'png_color_type',
    'interlace',
    'idat_median_size',
    'idat_size_cv',
    'idat_mode_size',
    'idat_mode_fraction',
    'idat_last_previous_ratio',
    'idat_compressed_raw_ratio',
    'filter_transition_rate',
    'filter_entropy_bits',
    'zlib_window_bits',
    'zlib_flevel',
] + [f'filter_{i}_fraction' for i in range(5)]
ENCODING_CATEGORICAL = ['chunk_order_normalized']
BROWSER_NUMERIC = ['pixel_ratio', 'color_depth', 'screen_width', 'screen_height', 'cores', 'memory']
BROWSER_CATEGORICAL = ['timezone', 'platform']
BROWSER = BROWSER_NUMERIC + BROWSER_CATEGORICAL
META = META_NUMERIC + META_CATEGORICAL
ENCODING = ENCODING_NUMERIC + ENCODING_CATEGORICAL
ENHANCED = BASE_PNG + META + ENCODING
PAIR_PREFIX = ['header_first_diff_offset', 'header_shared_prefix_ratio']
PAIR_DECODED = [
    'pair_chunk_order_equal',
    'pair_metadata_equal_fraction',
    'pair_metadata_comparable_count',
    'pair_icc_equal',
    'pair_filter_l1',
    'pair_compression_ratio_delta',
]
PLATFORM = ['has_gama', 'has_iccp', 'has_sbit', 'has_itxt', 'has_exif', 'Max']
CATEGORICAL = set(META_CATEGORICAL + ENCODING_CATEGORICAL + BROWSER_CATEGORICAL)
FORBIDDEN = {'filename', 'submission_id', 'evaluation_group', 'physical_device_id', 'file_sha256', 'icc_profile_sha256', 'label_manufacturer', 'label_model', 'label_category', 'user_agent', 'gpu_renderer', 'png_text_audit_json', 'is_full', 'capture_type', 'label_source', 'metadata_errors', 'extractor_version'}
RF_PARAMS = dict(n_estimators=200, max_depth=8, random_state=SEED, n_jobs=1)
# six settings checked inside the outer training folds
TUNING_GRID = [{
    'classifier__max_depth': [depth],
    'classifier__min_samples_leaf': [leaf],
    'classifier__max_features': [features],
    'classifier__class_weight': [weight],
} for depth, leaf, features, weight in [
    (8, 1, 'sqrt', None),
    (8, 2, 'sqrt', 'balanced'),
    (None, 2, 'sqrt', 'balanced'),
    (5, 2, 0.7, 'balanced'),
    (None, 4, 0.7, None),
    (8, 4, 'sqrt', 'balanced'),
]]

# clean values and check required columns and paired labels
def prepare_frame(raw):
    df = raw.copy().reset_index(drop=True)
    required = ['filename', 'submission_id', 'capture_type', 'file_sha256', 'label_manufacturer']
    missing = set(required + ENHANCED + BROWSER) - set(df)
    if missing:
        raise ValueError(f'Regenerate enhanced CSV; missing columns: {sorted(missing)}')
    if df.filename.duplicated().any():
        raise ValueError('Duplicate filename rows')
    for col in ['label_manufacturer', 'label_category']:
        if col in df:
            df[col] = df[col].astype('string').str.strip().str.casefold().replace({'': pd.NA})
    df['label_manufacturer'] = df.label_manufacturer.replace({'custom.pc': 'custom_pc'})
    for col in set(ENHANCED + BROWSER + PAIR_PREFIX + PAIR_DECODED) - CATEGORICAL:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    for col in CATEGORICAL:
        if col in df:
            df[col] = df[col].astype('string').str.strip().replace({
                '': pd.NA,
                'unknown': pd.NA,
                'None': pd.NA,
            })
            df[col] = df[col].astype(object).where(df[col].notna(), np.nan)
    for key in ['label_manufacturer', 'label_model', 'label_category', 'platform']:
        if key in df and (df.groupby('submission_id')[key].nunique(dropna=False) > 1).any():
            raise ValueError(f'Inconsistent {key} within a submission; correct the input manifest/JSON')
    if df.groupby('submission_id').capture_type.nunique().ne(df.groupby('submission_id').size()).any():
        raise ValueError('Multiple captures of the same kind within a submission')
    return df

# join submissions linked by file hashes or supplied device IDs
def attach_groups(df):
    df = df.copy()
    ids = df.submission_id.unique()
    parent = {x: x for x in ids}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        a, b = (root(a), root(b))
        if a != b:
            parent[max(a, b)] = min(a, b)
    if 'physical_device_id' in df:
        for _, part in df[df.physical_device_id.notna() & df.physical_device_id.astype(str).str.strip().ne('')].groupby('physical_device_id'):
            members = part.submission_id.tolist()
            for member in members[1:]:
                union(members[0], member)
    for _, part in df.groupby('file_sha256'):
        members = part.submission_id.tolist()
        for member in members[1:]:
            union(members[0], member)
    df['evaluation_group'] = df.submission_id.map(root)
    duplicate_rows = df[df.file_sha256.duplicated(keep=False)][['filename', 'submission_id', 'label_manufacturer', 'file_sha256', 'evaluation_group']]
    return (df, duplicate_rows)

# select supported classes and make grouped train/test folds
def cohort_and_splits(frame, target='label_manufacturer', min_groups=3, max_folds=3):
    valid = frame[target].notna() & frame[target].astype(str).str.strip().ne('')
    counts = frame.loc[valid].groupby(target).evaluation_group.nunique()
    eligible = counts[counts >= min_groups].index
    excluded = frame.loc[~valid | ~frame[target].isin(eligible)].copy()
    excluded['exclusion_reason'] = np.where(
        excluded[target].isna(),
        'missing target',
        f'fewer than {min_groups} independent evaluation groups',
    )
    cohort = frame.loc[valid & frame[target].isin(eligible)].copy().reset_index(drop=True)
    labels = sorted(cohort[target].unique())
    if len(labels) < 2:
        raise ValueError('At least two eligible classes are needed; inspect cohort exclusions')
    n = min(max_folds, int(cohort.groupby(target).evaluation_group.nunique().min()))
    if n < 2:
        raise ValueError('Insufficient groups for evaluation')
    splits = list(StratifiedGroupKFold(n_splits=n, shuffle=True, random_state=SEED).split(
        cohort,
        cohort[target],
        cohort.evaluation_group,
    ))
    audit = []
    seen = np.zeros(len(cohort), int)
    for k, (train, test) in enumerate(splits, 1):
        if set(cohort.iloc[train].evaluation_group) & set(cohort.iloc[test].evaluation_group):
            raise AssertionError('Group overlap')
        if set(cohort.iloc[train][target]) != set(labels):
            raise ValueError('Training fold missing a class. Review group support; no seed search is performed.')
        seen[test] += 1
        for role, ix in [('train', train), ('test', test)]:
            for label in labels:
                sub = cohort.iloc[ix]
                sub = sub[sub[target] == label]
                audit.append(dict(
                    fold=k,
                    role=role,
                    label=label,
                    screenshots=len(sub),
                    submissions=sub.submission_id.nunique(),
                    groups=sub.evaluation_group.nunique(),
                ))
    if not np.all(seen == 1):
        raise AssertionError('Each row must be tested exactly once')
    return (cohort, labels, splits, pd.DataFrame(audit), excluded)

# prepare numeric and categorical values and create the classifier
def make_model(columns, kind='rf', rf_params=None):
    bad = set(columns) & FORBIDDEN
    if bad:
        raise ValueError(f'Forbidden predictors: {bad}')
    if len(columns) != len(set(columns)):
        raise ValueError('Duplicate feature names')
    cat = [c for c in columns if c in CATEGORICAL]
    num = [c for c in columns if c not in CATEGORICAL]
    transforms = []
    if num:
        transforms.append(('numeric', SimpleImputer(strategy='median', keep_empty_features=True), num))
    if cat:
        transform = Pipeline([
            ('missing', SimpleImputer(strategy='constant', fill_value='__MISSING__', keep_empty_features=True)),
            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
        ])
        transforms.append(('categorical', transform, cat))
    params = {**RF_PARAMS, **(rf_params or {})}
    if kind == 'rf':
        clf = RandomForestClassifier(**params)
    elif kind == 'tree':
        clf = DecisionTreeClassifier(max_depth=4, random_state=SEED)
    else:
        clf = DummyClassifier(strategy='most_frequent')
    return Pipeline([('preprocess', ColumnTransformer(transforms)), ('classifier', clf)])

# calculate accuracy, balanced accuracy and macro F1
def metrics(y, pred, labels):
    return {
        'accuracy': accuracy_score(y, pred),
        'balanced_accuracy': balanced_accuracy_score(y, pred),
        'macro_f1': f1_score(y, pred, labels=labels, average='macro', zero_division=0),
    }

# fit each training fold and collect its test predictions
def evaluate(frame, target, labels, splits, columns, name, kind='rf', tune=False, rf_params=None):
    missing = set(columns) - set(frame)
    if missing:
        raise ValueError(f'Missing declared features: {missing}')
    pred = np.empty(len(frame), object)
    prob = np.zeros((len(frame), len(labels)))
    fold = np.zeros(len(frame), int)
    scores = []
    selection = []
    fitted_models = []
    search_tables = []
    for k, (train, test) in enumerate(splits, 1):
        model = make_model(columns, kind, rf_params)
        x = frame.iloc[train][columns]
        y = frame.iloc[train][target]
        g = frame.iloc[train].evaluation_group
        status = 'fixed settings'
        best = {}
        if tune:
            if kind != 'rf':
                raise ValueError('Tuning is defined only for the existing Random Forest')
            min_count = frame.iloc[train].groupby(target).evaluation_group.nunique().min()
            if min_count >= 2:
                inner = list(StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=SEED).split(x, y, g))
                valid = all((set(y.iloc[a]) == set(labels) and set(g.iloc[a]).isdisjoint(set(g.iloc[b])) for a, b in inner))
                if valid:
                    search = GridSearchCV(
                        model,
                        TUNING_GRID,
                        cv=inner,
                        scoring='f1_macro',
                        n_jobs=1,
                        refit=True,
                        error_score='raise',
                    )
                    search.fit(x, y)
                    model = search.best_estimator_
                    best = search.best_params_
                    status = 'nested two-fold grouped search'
                    table = pd.DataFrame(search.cv_results_)
                    table['outer_fold'] = k
                    search_tables.append(table)
                else:
                    status = 'tuning skipped: an inner training fold lacks a class'
            else:
                status = 'tuning skipped: fewer than two training groups in a class'
        if not status.startswith('nested'):
            model.fit(x, y)
        p = model.predict(frame.iloc[test][columns])
        pred[test] = p
        fold[test] = k
        pp = model.predict_proba(frame.iloc[test][columns])
        for j, label in enumerate(model.named_steps['classifier'].classes_):
            prob[test, labels.index(label)] = pp[:, j]
        scores.append({
            'experiment': name,
            'fold': k,
            'test_rows': len(test),
            **metrics(frame.iloc[test][target], p, labels),
        })
        selection.append({
            'fold': k,
            'status': status,
            'selected_parameters': json.dumps(best),
            'train_rows': len(train),
        })
        fitted_models.append(model)
    predictions = frame[['filename', 'submission_id', 'evaluation_group', target]].rename(columns={target: 'actual'}).copy()
    predictions['predicted'] = pred
    predictions['fold'] = fold
    predictions['correct'] = predictions.actual == pred
    predictions['confidence'] = prob.max(axis=1)
    for j, label in enumerate(labels):
        predictions['p_' + str(label)] = prob[:, j]
    report = pd.DataFrame(classification_report(frame[target], pred, labels=labels, output_dict=True, zero_division=0)).T
    counts = confusion_matrix(frame[target], pred, labels=labels)
    if counts.sum() != len(frame):
        raise AssertionError('Confusion matrix dropped observations')
    norm = counts / counts.sum(axis=1, keepdims=True)
    return dict(
        name=name,
        columns=columns,
        scores=pd.DataFrame(scores),
        predictions=predictions,
        report=report,
        confusion=pd.DataFrame(counts, index=labels, columns=labels),
        normalized=pd.DataFrame(norm, index=labels, columns=labels),
        pooled=metrics(frame[target], pred, labels),
        selection=pd.DataFrame(selection),
        models=fitted_models,
        searches=pd.concat(search_tables, ignore_index=True) if search_tables else pd.DataFrame(),
    )

# combine fold scores and pooled scores
def summarize(runs):
    rows = []
    for name, result in runs.items():
        row = {
            'experiment': name,
            'screenshots': len(result['predictions']),
            'submissions': result['predictions'].submission_id.nunique(),
            'evaluation_groups': result['predictions'].evaluation_group.nunique(),
        }
        for metric in ['accuracy', 'balanced_accuracy', 'macro_f1']:
            row[metric + '_fold_mean'] = result['scores'][metric].mean()
            row[metric + '_fold_sd'] = result['scores'][metric].std(ddof=0)
            row[metric + '_pooled'] = result['pooled'][metric]
        rows.append(row)
    return pd.DataFrame(rows).set_index('experiment')

# save predictions, scores and confusion matrices
def save_run(result, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for key in ['scores', 'predictions', 'report', 'confusion', 'normalized', 'selection', 'searches']:
        result[key].to_csv(
            out / (result['name'] + '_' + key + '.csv'),
            index=key in ['report', 'confusion', 'normalized'],
        )

# list the feature groups and data sources
def feature_dictionary():
    rows = []
    groups = [
        ('existing PNG', BASE_PNG, 'single PNG'),
        ('metadata values', META, 'single PNG'),
        ('encoding', ENCODING, 'single PNG'),
        ('browser', BROWSER, 'survey/browser'),
        ('byte-prefix comparison', PAIR_PREFIX, 'paired PNGs'),
        ('decoded comparison', PAIR_DECODED, 'paired PNGs'),
    ]
    for family, cols, source in groups:
        rows.extend(({
            'feature': c,
            'family': family,
            'source': source,
            'type': 'categorical' if c in CATEGORICAL else 'numeric',
        } for c in cols))
    return pd.DataFrame(rows)
