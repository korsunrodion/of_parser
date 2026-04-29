import pandas as pd
from scipy.stats import spearmanr
from base import fetch_df, clean


if __name__ == '__main__':
    df = fetch_df('@GgSwapMaster')
    df = clean(df)

    cols = ['user_id_num', 'subscribed_ts', 'risk_score']
    corr, pval = spearmanr(df[cols])

    corr_df = pd.DataFrame(corr, index=cols, columns=cols).round(4)
    pval_df = pd.DataFrame(pval, index=cols, columns=cols).round(4)

    print("Spearman correlation matrix:")
    print(corr_df)
    print("\np-value matrix:")
    print(pval_df)
