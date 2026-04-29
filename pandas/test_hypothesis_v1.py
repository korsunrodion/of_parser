import pandas as pd
from scipy.stats import chi2_contingency
from base import fetch_df, clean


def detect_bursts(df: pd.DataFrame, window_minutes: int = 10, min_count: int = 6) -> pd.DataFrame:
    window = pd.Timedelta(minutes=window_minutes)
    df = df.sort_values('subscribed_at').copy()
    times = df['subscribed_at']

    in_burst = pd.Series(False, index=df.index)
    for i, t in enumerate(times):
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

    for i, t in df[df['in_burst']].iterrows():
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


def label_condition(df: pd.DataFrame, window_minutes: int = 10, min_count: int = 2) -> pd.DataFrame:
    """
    Label each row with whether it satisfies the condition:
    same first-3-digit prefix group AND subscribed within a burst window of that group.
    """
    window = pd.Timedelta(minutes=window_minutes)
    df = df.copy()
    df['id_prefix'] = df['user_id_num'].astype(str).str[:6]
    df['condition'] = False

    for prefix, group in df.groupby('id_prefix'):
        if len(group) < min_count:
            continue
        times = group['subscribed_at']
        for _, anchor in group.iterrows():
            t = anchor['subscribed_at']
            mask = (times >= t) & (times < t + window)
            if mask.sum() >= min_count:
                df.loc[group[mask].index, 'condition'] = True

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


HIGH_RISK_LEVELS = {'High', 'Very High', 'Extreme'}


def test_iff_hypothesis(df: pd.DataFrame, levels: list[str] or None):
    """
    mode='any'  — risky means any level except 'No risk'
    mode='high' — risky means only High, Very High, or Extreme
    """
    if levels is not None:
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
    print(f"{'risky=True':30s} {tp:>12} {fn:>12}  ← risky but no condition = necessity failures")
    print(f"{'risky=False':30s} {fp:>12} {tn:>12}  ← condition but not risky = sufficiency failures")

    # false_negatives = df[~df['condition'] & df['is_risky']].sort_values('subscribed_at')
    # if not false_negatives.empty:
    #     print(f"\nRisky but no condition ({len(false_negatives)} rows):")
    #     for _, row in false_negatives.iterrows():
    #         print(f"  user_id={row['user_id_num']:<12.0f}  prefix={row['id_prefix']}  {row['subscribed_at'].strftime('%d/%m %H:%M:%S')}  risk={row['risk_level']}")

    print(f"\nPrecision  (IF condition → risky):       {precision:.2%}  {'✓' if precision > 0.9 else '✗'}")
    print(f"Recall     (ONLY IF risky → condition):  {recall:.2%}  {'✓' if recall > 0.9 else '✗'}")

    if precision > 0.9 and recall > 0.9:
        print("\n=> Both directions hold — hypothesis supported as IF AND ONLY IF")
    elif precision > 0.9:
        print("\n=> Condition is sufficient but NOT necessary (some risky entries outside condition)")
    elif recall > 0.9:
        print("\n=> Condition is necessary but NOT sufficient (some condition entries are not risky)")
    else:
        print("\n=> Neither direction holds strongly — hypothesis not supported")


if __name__ == '__main__':
    model_list = ['Alisha 💗 GG swaps']
    # df = fetch_df(model_list)
    df = fetch_df()
    df = clean(df)

    df = label_condition(df, window_minutes=10, min_count=2)
    # log_condition_groups(df)

    print(len(df))
    print('=== any risk ===')
    test_iff_hypothesis(df, levels=None)
    # print('\n=== high/extreme risk only ===')
    # test_iff_hypothesis(df, levels=['Extreme'])
