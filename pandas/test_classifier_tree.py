import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold
from base import fetch_df, clean

MAX_TIME_DELTA_MINUTES = 60 * 4
MAX_ID_RANGE = 50000

RISK_ORDER = ['Extreme', 'Very High', 'High', 'Low']

THRESHOLDS = [
    # list(reversed(RISK_ORDER))[: i + 1] for i in range(len(RISK_ORDER))
    [t] for t in RISK_ORDER
]

FEATURES = ['log_min_id_diff', 'log_min_time_diff', 'partner_count', 'close_id_count']


def compute_per_user(df: pd.DataFrame) -> pd.DataFrame:
    window = pd.Timedelta(minutes=MAX_TIME_DELTA_MINUTES)
    times = df['subscribed_at']
    rows = []

    for _, user in df.iterrows():
        t = user['subscribed_at']
        mask = (
            (times >= t - window) & (times <= t + window) &
            (df['tracking_model_name'] == user['tracking_model_name']) &
            (df['user_name'] != user['user_name'])
        )
        partners = df[mask]
        if partners.empty:
            min_id_diff = float('nan')
            min_time_diff = float('nan')
            partner_count = float('nan')
            close_id_count = float('nan')
        else:
            id_diffs = (partners['user_id_num'] - user['user_id_num']).abs()
            min_id_diff = id_diffs.min()
            min_time_diff = (partners['subscribed_at'] - t).abs().dt.total_seconds().min() / 60
            partner_count = len(partners)
            close_id_count = (id_diffs <= MAX_ID_RANGE).sum()

        rows.append({
            'user_name': user['user_name'],
            'risk_level': user['risk_level'],
            'min_id_diff': min_id_diff,
            'min_time_diff_min': min_time_diff,
            'partner_count': partner_count,
            'close_id_count': close_id_count,
        })

    result = pd.DataFrame(rows).dropna()
    result['log_min_id_diff'] = np.log1p(result['min_id_diff'])
    result['log_min_time_diff'] = np.log1p(result['min_time_diff_min'])
    return result


def fit_threshold(per_user: pd.DataFrame, levels: list[str]):
    label = ' | '.join(levels)
    subset = per_user[per_user['risk_level'].isin(levels + ['No risk'])].copy()
    subset['is_risky'] = subset['risk_level'].isin(levels)

    X = subset[FEATURES].values
    y = subset['is_risky'].astype(int).values

    if y.sum() == 0 or y.sum() == len(y):
        print(f"\n[{label}] — skipped (all same class)")
        return

    n_pos = y.sum()
    n_neg = len(y) - n_pos
    scale = np.sqrt(n_neg / n_pos)  # softer than full ratio to balance precision/recall

    model = GradientBoostingClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_leaf=10,
    )
    sample_weight = np.where(y == 1, scale, 1.0)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = np.zeros_like(y)
    for train_idx, val_idx in cv.split(X, y):
        fold = GradientBoostingClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, min_samples_leaf=10,
        )
        fold.fit(X[train_idx], y[train_idx], sample_weight=sample_weight[train_idx])
        y_pred_cv[val_idx] = fold.predict(X[val_idx])

    # refit on full data to get feature importances
    model.fit(X, y, sample_weight=sample_weight)

    print(f"\n=== Threshold: {label} ===")
    importances = dict(zip(FEATURES, model.feature_importances_))
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {feat:<22} importance: {imp:.4f}")

    print("Cross-validated (5-fold):")
    print(classification_report(y, y_pred_cv, target_names=['No risk', label], zero_division=0))


def weight_sweep(per_user: pd.DataFrame, levels: list[str], scales: list[float]):
    label = ' | '.join(levels)
    subset = per_user[per_user['risk_level'].isin(levels + ['No risk'])].copy()
    subset['is_risky'] = subset['risk_level'].isin(levels)

    X = subset[FEATURES].values
    y = subset['is_risky'].astype(int).values
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print(f"\n=== Weight sweep: {label} ===")
    print(f"  {'scale':>6}  {'precision':>9}  {'recall':>6}  {'f1':>6}")

    for scale in scales:
        sample_weight = np.where(y == 1, scale, 1.0)
        y_pred_cv = np.zeros_like(y)
        for train_idx, val_idx in cv.split(X, y):
            fold = GradientBoostingClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, min_samples_leaf=10,
            )
            fold.fit(X[train_idx], y[train_idx], sample_weight=sample_weight[train_idx])
            y_pred_cv[val_idx] = fold.predict(X[val_idx])

        from sklearn.metrics import precision_recall_fscore_support
        p, r, f, _ = precision_recall_fscore_support(y, y_pred_cv, pos_label=1, average='binary', zero_division=0)
        print(f"  {scale:>6.2f}  {p:>9.2%}  {r:>6.2%}  {f:>6.2%}")


def learning_curve_check(per_user: pd.DataFrame, levels: list[str]):
    from sklearn.metrics import f1_score

    label = ' | '.join(levels)
    subset = per_user[per_user['risk_level'].isin(levels + ['No risk'])].copy()
    subset['is_risky'] = subset['risk_level'].isin(levels)

    X = subset[FEATURES].values
    y = subset['is_risky'].astype(int).values

    n_pos = y.sum()
    n_neg = len(y) - n_pos
    scale = np.sqrt(n_neg / n_pos)

    rng = np.random.default_rng(42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    print(f"\n=== Learning curve: {label} ===")
    print(f"  {'n_train':>8}  {'val_f1':>8}  {'std':>6}")

    for frac in [0.2, 0.4, 0.6, 0.8, 1.0]:
        chosen = np.concatenate([
            rng.choice(pos_idx, max(10, int(len(pos_idx) * frac)), replace=False),
            rng.choice(neg_idx, max(10, int(len(neg_idx) * frac)), replace=False),
        ])
        X_s, y_s = X[chosen], y[chosen]
        sw = np.where(y_s == 1, scale, 1.0)

        f1s = []
        for train_idx, val_idx in cv.split(X_s, y_s):
            fold = GradientBoostingClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, min_samples_leaf=10,
            )
            fold.fit(X_s[train_idx], y_s[train_idx], sample_weight=sw[train_idx])
            f1s.append(f1_score(y_s[val_idx], fold.predict(X_s[val_idx]), pos_label=1, zero_division=0))

        n_train = int(len(X_s) * 0.8)
        print(f"  {n_train:>8}  {np.mean(f1s):>8.3f}  {np.std(f1s):>6.3f}")


if __name__ == '__main__':
    df = fetch_df()
    df = clean(df)

    per_user = compute_per_user(df)

    print(f"Total users with a same-model partner: {len(per_user)}")
    print(f"Risk distribution:\n{per_user['risk_level'].value_counts()}\n")

    for levels in THRESHOLDS:
        fit_threshold(per_user, levels)

    n_pos = (per_user['risk_level'] == 'Low').sum()
    n_neg = (per_user['risk_level'] == 'No risk').sum()
    full_ratio = n_neg / n_pos
    scales = [1.0, 2.0, 3.0, 5.0, round(np.sqrt(full_ratio), 1), round(full_ratio / 4, 1), round(full_ratio, 1)]
    weight_sweep(per_user, ['Low'], sorted(set(scales)))

    learning_curve_check(per_user, ['Low'])
