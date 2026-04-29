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
    df['id_prefix'] = df['user_id_num'].astype(str).str[:3]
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


def log_bursts(df: pd.DataFrame, window_minutes: int = 10):
    """Print each burst window with its members, prefixes, and risk levels."""
    window = pd.Timedelta(minutes=window_minutes)
    df = df.sort_values('subscribed_at')
    times = df['subscribed_at']
    seen_windows = set()

    burst_n = 0
    for i, row in df[df['in_burst']].iterrows():
        t = row['subscribed_at']
        mask = (times >= t) & (times < t + window)
        members = df[mask]

        key = frozenset(members.index)
        if key in seen_windows:
            continue
        seen_windows.add(key)

        burst_n += 1
        prefixes = members['id_prefix'].unique()
        shared = len(prefixes) == 1

        print(f"\n--- Burst #{burst_n}  [{t.strftime('%H:%M:%S')} — {(t + window).strftime('%H:%M:%S')}]  members={len(members)}  shared_prefix={shared} ---")
        for _, m in members.iterrows():
            risky = m['risk_level'] != 'No risk'
            flag = '!' if risky else ' '
            print(f"  {flag} user_id={m['user_id_num']:<12.0f} prefix={m['id_prefix']}  subscribed={m['subscribed_at'].strftime('%H:%M:%S')}  risk={m['risk_level']}")


if __name__ == '__main__':
    df = fetch_df('@GgSwapMaster')
    df = clean(df)

    df = detect_bursts(df, window_minutes=10, min_count=2)
    df = shared_id_prefix(df)

    log_bursts(df, window_minutes=10)

    print('\n' + '='*60)
    test_hypothesis(df)
