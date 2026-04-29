// Auto-generated tree classifier. Load classifier_trees.json and call predictRisk().

const RISK_CASCADE = ['Extreme', 'Very High', 'High', 'Low'];
const WINDOWS_MINUTES = [60, 240, 1440, 10080]; // 1h, 4h, 24h, 7d
const WINDOWS_H = [1, 4, 24, 168];
const MAX_ID_RANGE = 50000;

function evalTree(node, row) {
  if ('label' in node) return node.label;
  return evalTree(
    row[node.feature] <= node.threshold ? node.left : node.right,
    row
  );
}

/**
 * Compute features for one user against a list of same-model partners.
 * partners: array of { user_id_num, subscribed_at (Date) }
 * user:     { user_id_num, subscribed_at (Date) }
 */
function computeFeatures(user, partners) {
  const tMs = user.subscribed_at.getTime();
  const row = {};

  for (let i = 0; i < WINDOWS_MINUTES.length; i++) {
    const wMs = WINDOWS_MINUTES[i] * 60 * 1000;
    const wH = WINDOWS_H[i];
    const inWindow = partners.filter(p => Math.abs(p.subscribed_at.getTime() - tMs) <= wMs);

    if (inWindow.length === 0) {
      row[`log_min_id_diff_${wH}h`] = 0;
      row[`close_id_count_${wH}h`] = 0;
      row[`partner_count_${wH}h`] = 0;
    } else {
      const idDiffs = inWindow.map(p => Math.abs(p.user_id_num - user.user_id_num));
      row[`log_min_id_diff_${wH}h`] = Math.log1p(Math.min(...idDiffs));
      row[`close_id_count_${wH}h`] = idDiffs.filter(d => d <= MAX_ID_RANGE).length;
      row[`partner_count_${wH}h`] = inWindow.length;
    }
  }

  const allTimeDiffs = partners.map(p => Math.abs(p.subscribed_at.getTime() - tMs) / 60000);
  row['log_min_time_diff'] = allTimeDiffs.length > 0 ? Math.log1p(Math.min(...allTimeDiffs)) : 0;

  return row;
}

/**
 * Predict risk level for a user.
 * trees:    parsed classifier_trees.json
 * user:     { user_id_num, subscribed_at: Date }
 * partners: same-model users within the max window (excluding this user)
 *           each: { user_id_num, subscribed_at: Date }
 * Returns:  'Extreme' | 'Very High' | 'High' | 'Low' | 'No risk'
 */
function predictRisk(trees, user, partners) {
  const row = computeFeatures(user, partners);
  for (const level of RISK_CASCADE) {
    const tree = trees.thresholds[level];
    if (!tree) continue;
    if (evalTree(tree, row) === 1) return level;
  }
  return 'No risk';
}

module.exports = { predictRisk, computeFeatures };
