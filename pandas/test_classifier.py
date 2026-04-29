import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from base import fetch_df, clean

MAX_TIME_DELTA_MINUTES = 60 * 24
MAX_ID_RANGE = 10000

RISK_ORDER = ['Extreme', 'Very High', 'High', 'Low']

THRESHOLDS = [
    # RISK_ORDER[: i + 1] for i in range(len(RISK_ORDER))
    [t] for t in RISK_ORDER
]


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
            'total_chargebacks': user['total_chargebacks'],
            'min_id_diff': min_id_diff,
            'min_time_diff_min': min_time_diff,
            'partner_count': partner_count,
            'close_id_count': close_id_count,
        })

    return pd.DataFrame(rows).dropna()


def fit_threshold(per_user: pd.DataFrame, levels: list[str]):
    label = ' | '.join(levels)
    per_user = per_user[per_user['risk_level'].isin(levels + ['No risk'])].copy()
    per_user['is_risky'] = per_user['risk_level'].isin(levels)

    capped = per_user.copy()
    capped['log_min_id_diff'] = np.log1p(capped['min_id_diff'])
    capped['log_min_time_diff'] = np.log1p(capped['min_time_diff_min'])

    X = capped[['log_min_id_diff', 'log_min_time_diff', 'partner_count', 'close_id_count']].values
    y = capped['is_risky'].astype(int).values

    if y.sum() == 0 or y.sum() == len(y):
        print(f"\n[{label}] — skipped (all same class)")
        return

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(class_weight='balanced', max_iter=1000)
    model.fit(X_scaled, y)

    w = model.coef_[0] / scaler.scale_
    b = model.intercept_[0] - (model.coef_[0] * scaler.mean_ / scaler.scale_).sum()

    feature_names = ['log_min_id_diff', 'log_min_time_diff', 'partner_count', 'close_id_count']
    print(f"\n=== Threshold: {label} ===")
    terms = '  +  '.join(f'{w[i]:.6f} x {feature_names[i]}' for i in range(len(w)))
    print(f"  {terms}  +  {b:.4f}  =  0")

    y_pred = model.predict(X_scaled)
    print(classification_report(y, y_pred, target_names=['No risk', label], zero_division=0))


if __name__ == '__main__':
    df = fetch_df()
    df = clean(df)

    per_user = compute_per_user(df)

    print(f"Total users with a same-model partner: {len(per_user)}")
    print(f"Risk distribution:\n{per_user['risk_level'].value_counts()}\n")

    features = ['min_id_diff', 'min_time_diff_min', 'partner_count', 'close_id_count', 'total_chargebacks']
    low_vs_norisk = per_user[per_user['risk_level'].isin(['Low', 'No risk'])]
    print("Feature means — Low vs No risk:")
    print(low_vs_norisk.groupby('risk_level')[features].mean().to_string())
    print()

    for levels in THRESHOLDS:
        fit_threshold(per_user, levels)
