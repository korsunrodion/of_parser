import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
from db import db, Subscription


def fetch_df() -> pd.DataFrame:
    db.connect(reuse_if_open=True)
    rows = Subscription.select().dicts()
    return pd.DataFrame(list(rows))


if __name__ == '__main__':
    df = fetch_df()

    total = len(df)
    empty_subscribed_at = df['subscribed_at'].isna() | (df['subscribed_at'].str.strip() == '')
    empty_count = empty_subscribed_at.sum()

    print(f"Total entries:              {total}")
    print(f"Empty subscribed_at:        {empty_count} ({empty_count / total * 100:.1f}%)")
    print(f"With subscribed_at:         {total - empty_count}")
