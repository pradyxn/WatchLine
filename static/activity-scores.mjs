export const ACTIVITY_SCORE_LABELS = Object.freeze([
  "SITTING",
  "STANDING",
  "WALKING",
  "USING AN OBJECT",
  "LYING / RESTING",
  "POSSIBLE FALL · REVIEW",
  "UNCLEAR / OTHER",
  "NO PERSON VISIBLE",
]);

export function isValidActivityScores(scores, labels = ACTIVITY_SCORE_LABELS) {
  if (!scores || typeof scores !== "object" || Array.isArray(scores)) return false;
  const values = labels.map((label) => scores[label]);
  if (values.some((value) => typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 100)) {
    return false;
  }
  const total = values.reduce((sum, value) => sum + value, 0);
  return Math.abs(total - 100) <= 0.2;
}

export function rankActivityScores(scores, labels = ACTIVITY_SCORE_LABELS) {
  if (!isValidActivityScores(scores, labels)) return [];
  return [...labels].sort((left, right) => scores[right] - scores[left]);
}
