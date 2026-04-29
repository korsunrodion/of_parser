import pandas as pd
from scipy.stats import chi2_contingency
from base import fetch_df, clean


def detect_bursts(df: pd.DataFrame, window_minutes: int = 10, min_count: int = 6) -> pd.DataFrame:
    window = pd.Timedelta(minutes=window_minutes)
    df = df.sort_values('subscribed_at').copy()
    times = df['subscribed_at']

    in_burst = pd.Series(False, index=df.index)
    for _, t in enumerate(times):
        count = ((times >= t) & (times < t + window)).sum()
        if count >= min_count:
            mask = (times >= t) & (times < t + window)
            in_burst[mask] = True

    df['in_burst'] = in_burst
    return df


def shared_id_prefix(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each burst window, check if all members share the same first 3 digits of user_id.
    Adds column 'shared_prefix' = True if the burst has a common prefix.
    """
    df = df.copy()
    df['id_prefix'] = df['user_id_num'].astype(str).str[:6]
    df['shared_prefix'] = False

    window = pd.Timedelta(minutes=10)
    times = df['subscribed_at']

    for _, t in df[df['in_burst']].iterrows():
        mask = (times >= t['subscribed_at']) & (times < t['subscribed_at'] + window)
        window_df = df[mask]
        if window_df['id_prefix'].nunique() == 1:
            df.loc[mask, 'shared_prefix'] = True

    return df


def test_hypothesis(df: pd.DataFrame):
    """
    Hypothesis: risk level is not 'No risk' only when:
      1. the subscription is part of a burst
      2. the burst members share the same first 3 digits of user_id
    """
    df['is_risky'] = df['risk_level'] != 'No risk'
    df['matches_hypothesis'] = df['in_burst'] & df['shared_prefix']

    total = len(df)
    risky = df['is_risky'].sum()
    matches = df['matches_hypothesis'].sum()
    risky_and_matches = (df['is_risky'] & df['matches_hypothesis']).sum()
    risky_but_no_match = (df['is_risky'] & ~df['matches_hypothesis']).sum()
    not_risky_but_matches = (~df['is_risky'] & df['matches_hypothesis']).sum()

    print(f"Total:                              {total}")
    print(f"Risky (not 'No risk'):              {risky}")
    print(f"Matches hypothesis (burst+prefix):  {matches}")
    print(f"Risky AND matches hypothesis:       {risky_and_matches}")
    print(f"Risky but does NOT match:           {risky_but_no_match}  (false negatives)")
    print(f"Matches but not risky:              {not_risky_but_matches}  (false positives)")

    if matches > 0:
        precision = risky_and_matches / matches
        print(f"\nPrecision (of hypothesis):  {precision:.2%}")
    if risky > 0:
        recall = risky_and_matches / risky
        print(f"Recall (of hypothesis):     {recall:.2%}")

    # Chi-square: does matching the hypothesis associate with higher risk?
    contingency = pd.crosstab(df['matches_hypothesis'], df['is_risky'])
    print("\nContingency table (hypothesis match vs risky):")
    print(contingency)
    chi2, p, dof, _ = chi2_contingency(contingency)
    print(f"\nChi-square: chi2={chi2:.4f}  p={p:.4f}  dof={dof}")
    if p < 0.05:
        print("=> Hypothesis conditions significantly associate with high risk (p < 0.05)")
    else:
        print("=> No significant association found")


def label_condition(df: pd.DataFrame, window_minutes: int = 30, min_count: int = 2, id_range_threshold: int = 2000, same_model_only: bool = False) -> pd.DataFrame:
    """
    Label each row as condition=True if it belongs to a burst window where:
    - min_count+ distinct users subscribed within window_minutes
    - the range of their user_id_num values is within id_range_threshold
    - same_model_only: if True, only consider subscriptions to the same tracking_model_name
    """
    window = pd.Timedelta(minutes=window_minutes)
    df = df.copy()
    df['condition'] = False
    times = df['subscribed_at']

    for _, anchor in df.iterrows():
        t = anchor['subscribed_at']
        mask = (times >= t) & (times < t + window)
        if same_model_only:
            mask &= df['tracking_model_name'] == anchor['tracking_model_name']
        window_df = df[mask].sort_values('user_id_num')

        if window_df['user_name'].nunique() < min_count:
            continue

        # slide over sorted user_ids: find any cluster of min_count within threshold
        ids = window_df['user_id_num'].values
        names = window_df['user_name'].values
        for j in range(len(ids)):
            cluster_mask = (ids >= ids[j]) & (ids <= ids[j] + id_range_threshold)
            if len(set(names[cluster_mask])) >= min_count:
                cluster_idx = window_df.index[cluster_mask]
                df.loc[cluster_idx, 'condition'] = True

    return df


def log_condition_groups(df: pd.DataFrame):
    print("=== Condition groups (same prefix + burst) ===\n")
    for prefix, group in df.groupby('id_prefix'):
        cond = group[group['condition']]
        if cond.empty:
            continue
        print(f"Prefix {prefix}  ({len(cond)} members in burst):")
        for _, row in cond.sort_values('subscribed_at').iterrows():
            risky = row['risk_level'] != 'No risk'
            flag = '!' if risky else ' '
            print(f"  {flag} user_id={row['user_id_num']:<12.0f}  {row['subscribed_at'].strftime('%d/%m %H:%M:%S')}  risk={row['risk_level']}")
    print()


SEARCH_WINDOW_MINUTES = 60 * 24

# Coefficients from logistic regression (test_classifier.py), one entry per level
# Run test_classifier.py to refresh coefficients after data changes
THRESHOLDS = [
    # (levels,         w_id,      w_time,     intercept)
    (['Extreme'],      -0.003086, -0.030488,  6.0067),
    (['Very High'],    -0.003018, -0.020614,  6.0098),  # TODO: refresh with individual fit
    (['High'],         -0.003041, -0.004126,  5.8731),  # TODO: refresh with individual fit
    (['Low'],          -0.002802, -0.002088,  5.8107),
]


def label_condition_linear(df: pd.DataFrame, w_id: float, w_time: float, intercept: float,
                            same_model_only: bool = True) -> pd.DataFrame:
    window = pd.Timedelta(minutes=SEARCH_WINDOW_MINUTES)
    df = df.copy()
    df['condition'] = False
    times = df['subscribed_at']

    for i, user in df.iterrows():
        t = user['subscribed_at']
        mask = (
            (times >= t - window) & (times <= t + window) &
            (df['user_name'] != user['user_name'])
        )
        if same_model_only:
            mask &= df['tracking_model_name'] == user['tracking_model_name']

        partners = df[mask]
        if partners.empty:
            continue

        min_id_diff = (partners['user_id_num'] - user['user_id_num']).abs().min()
        min_time_diff = (partners['subscribed_at'] - t).abs().dt.total_seconds().min() / 60

        if w_id * min_id_diff + w_time * min_time_diff + intercept > 0:
            df.loc[i, 'condition'] = True

    return df


HIGH_RISK_LEVELS = {'High', 'Very High', 'Extreme'}


def label_condition_cascade(df: pd.DataFrame, thresholds: list, same_model_only: bool = True) -> pd.DataFrame:
    """
    Apply thresholds in order (Extreme → Very High → High → Low).
    Each user is classified by the first threshold whose linear boundary they cross.
    Partners are always looked up from the full df regardless of their own classification.
    """
    df = df.copy()
    df['predicted_risk'] = 'No risk'

    for levels, w_id, w_time, intercept in thresholds:
        level = levels[0]
        labeled = label_condition_linear(df, w_id, w_time, intercept, same_model_only)
        unclassified = df['predicted_risk'] == 'No risk'
        df.loc[unclassified & labeled['condition'], 'predicted_risk'] = level

    df['condition'] = df['predicted_risk'] != 'No risk'
    return df


def test_iff_hypothesis(df: pd.DataFrame, levels: list[str] or None):
    """
    mode='any'  — risky means any level except 'No risk'
    mode='high' — risky means only High, Very High, or Extreme
    """
    if levels is not None:
        # Exclude intermediate risk levels (same as test_classifier)
        df = df[df['risk_level'].isin(levels + ['No risk'])].copy()
        df['is_risky'] = df['risk_level'].isin(levels)
        label = ", ".join(levels)
    else:
        df['is_risky'] = df['risk_level'] != 'No risk'
        label = "any risk except No risk"

    print(f"Risk definition: {label}\n")

    tp = (df['condition'] & df['is_risky']).sum()    # condition AND risky
    fp = (df['condition'] & ~df['is_risky']).sum()   # condition but NOT risky  (sufficiency fails)
    fn = (~df['condition'] & df['is_risky']).sum()   # risky but NOT condition  (necessity fails)
    tn = (~df['condition'] & ~df['is_risky']).sum()  # neither

    precision = tp / (tp + fp) if (tp + fp) else 0  # "if": condition → risky
    recall    = tp / (tp + fn) if (tp + fn) else 0  # "only if": risky → condition

    print(f"{'':30s} {'condition=T':>12} {'condition=F':>12}")
    print(f"{'risky=True':30s} {tp:>12} {fn:>12}  <- risky but no condition = necessity failures")
    print(f"{'risky=False':30s} {fp:>12} {tn:>12}  <- condition but not risky = sufficiency failures")

    false_negatives = df[~df['condition'] & df['is_risky']].sort_values('subscribed_at')
    if not false_negatives.empty:
        print(f"\nRisky but no condition ({len(false_negatives)} rows):")
        for _, row in false_negatives.iterrows():
            print(f"  user_id={row['user_id_num']:<12.0f}  {row['subscribed_at'].strftime('%d/%m %H:%M:%S')}  risk={row['risk_level']}")

    false_positives = df[df['condition'] & ~df['is_risky']].sort_values('subscribed_at')
    if not false_positives.empty:
        print(f"\nCondition matched but not risky ({len(false_positives)} rows):")
        for _, row in false_positives.iterrows():
            print(f"  user_id={row['user_id_num']:<12.0f}  {row['subscribed_at'].strftime('%d/%m %H:%M:%S')}  risk={row['risk_level']}")

    print(f"\nPrecision  (IF condition -> risky):       {precision:.2%}  {'OK' if precision > 0.9 else 'FAIL'}")
    print(f"Recall     (ONLY IF risky -> condition):  {recall:.2%}  {'OK' if recall > 0.9 else 'FAIL'}")

    if precision > 0.9 and recall > 0.9:
        print("\n=> Both directions hold — hypothesis supported as IF AND ONLY IF")
    elif precision > 0.9:
        print("\n=> Condition is sufficient but NOT necessary (some risky entries outside condition)")
    elif recall > 0.9:
        print("\n=> Condition is necessary but NOT sufficient (some condition entries are not risky)")
    else:
        print("\n=> Neither direction holds strongly — hypothesis not supported")


class Tee:
    def __init__(self, filepath):
        import sys
        self._file = open(filepath, 'w', encoding='utf-8')
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        import sys
        sys.stdout = self._stdout
        self._file.close()


if __name__ == '__main__':
    tee = Tee('log.txt')
    model_list = [
        "Alisha 💗 GG swaps",
        "Accepting clients 🤩 GG, SFS/Posts, TG and drop assistant",
        "Ashley (casy)",
        "@Zennaxbby",
        "Selena top 0,4%🦋 GG",
        "@flairgg",
        "Ashley (camila)",
        "@ggnoemie",
        "gosha",
        "@Patillaloca",
    ]
    df = fetch_df(model_list)
    # df = fetch_df(['@abigailtop1'])
    print(df)
    df = clean(df)
    
    for levels, w_id, w_time, intercept in THRESHOLDS:
        print(f"\n{'='*60}")
        labeled = label_condition_linear(df, w_id, w_time, intercept, same_model_only=True)
        test_iff_hypothesis(labeled, levels=levels)

    tee.close()
