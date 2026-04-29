import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from base import fetch_df, clean

MAX_ID_RANGE = 50000
WINDOW_MINUTES = 60 * 24  # 24h, same as classifier


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    window = pd.Timedelta(minutes=WINDOW_MINUTES)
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
            min_id_diff = np.nan
            min_time_diff = np.nan
            partner_count = np.nan
            close_id_count = np.nan
        else:
            id_diffs = (partners['user_id_num'] - user['user_id_num']).abs()
            min_id_diff = id_diffs.min()
            min_time_diff = (partners['subscribed_at'] - t).abs().dt.total_seconds().min() / 60
            partner_count = len(partners)
            close_id_count = (id_diffs <= MAX_ID_RANGE).sum()
        rows.append({
            'user_name': user['user_name'],
            'tracking_model_name': user['tracking_model_name'],
            'risk_level': user['risk_level'],
            'min_id_diff': min_id_diff,
            'min_time_diff_min': min_time_diff,
            'partner_count': partner_count,
            'close_id_count': close_id_count,
        })
    return pd.DataFrame(rows).dropna()


FEATURES = ['min_id_diff', 'min_time_diff_min', 'partner_count', 'close_id_count']


def compare_splits(old: pd.DataFrame, new: pd.DataFrame):
    print("=== Risk distribution ===")
    dist = pd.DataFrame({
        'old': old['risk_level'].value_counts(),
        'new': new['risk_level'].value_counts(),
    }).fillna(0).astype(int)
    print(dist.to_string())

    print("\n=== Feature medians per risk level ===")
    for level in ['No risk', 'Low', 'High', 'Very High', 'Extreme']:
        o = old[old['risk_level'] == level]
        n = new[new['risk_level'] == level]
        if o.empty and n.empty:
            continue
        print(f"\n  {level}  (old n={len(o)}, new n={len(n)})")
        for feat in FEATURES:
            o_med = o[feat].median() if not o.empty else float('nan')
            n_med = n[feat].median() if not n.empty else float('nan')
            print(f"    {feat:<22}  old={o_med:>10.1f}   new={n_med:>10.1f}")

    print("\n=== Models in new data only ===")
    old_models = set(old['tracking_model_name'])
    new_models = set(new['tracking_model_name'])
    only_new = new_models - old_models
    safe = [m.encode('ascii', errors='replace').decode('ascii') for m in sorted(only_new)[:10]]
    print(f"  {len(only_new)} new models: {safe}")

    print("\n=== Low risk: feature distributions ===")
    for label, df in [('old', old), ('new', new)]:
        sub = df[df['risk_level'] == 'Low']
        if sub.empty:
            continue
        print(f"\n  [{label}]")
        for feat in FEATURES:
            q = sub[feat].quantile([0.25, 0.5, 0.75]).values
            print(f"    {feat:<22}  p25={q[0]:>10.1f}  p50={q[1]:>10.1f}  p75={q[2]:>10.1f}")


if __name__ == '__main__':
    df_v1 = clean(fetch_df(v1=True))
    df_all = clean(fetch_df())
    df_new = df_all[~df_all['user_name'].isin(df_v1['user_name']) |
                    ~df_all['tracking_model_name'].isin(df_v1['tracking_model_name'])]

    print(f"Old rows: {len(df_v1)}  |  All rows: {len(df_all)}  |  New rows: {len(df_new)}\n")

    print("Computing features for old data...")
    feat_old = compute_features(df_v1)
    print("Computing features for new data...")
    feat_new = compute_features(df_new)

    compare_splits(feat_old, feat_new)
