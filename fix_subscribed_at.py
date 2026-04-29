import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from datetime import datetime
from db import db, Subscription

SOURCE_FMT = '%d/%m/%Y %I:%M%p'
TARGET_FMT = '%Y-%m-%d %H:%M:%S'


def fix_subscribed_at():
    db.connect(reuse_if_open=True)

    rows = Subscription.select(Subscription.id, Subscription.subscribed_at).where(
        Subscription.subscribed_at.is_null(False)
    )

    updated = 0
    skipped = 0
    already_ok = 0

    for row in rows:
        raw = row.subscribed_at
        if not raw:
            skipped += 1
            continue

        try:
            # Already in target format — skip
            datetime.strptime(raw, TARGET_FMT)
            already_ok += 1
            continue
        except ValueError:
            pass

        try:
            parsed = datetime.strptime(raw.strip(), SOURCE_FMT)
        except ValueError:
            print(f'  [WARN] id={row.id} unrecognised value: {raw!r}')
            skipped += 1
            continue

        Subscription.update(subscribed_at=parsed.strftime(TARGET_FMT)).where(
            Subscription.id == row.id
        ).execute()
        updated += 1

    print(f'Done — updated: {updated}, already ok: {already_ok}, skipped: {skipped}')


if __name__ == '__main__':
    fix_subscribed_at()
