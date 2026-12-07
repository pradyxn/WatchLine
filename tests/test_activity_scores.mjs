import test from "node:test";
import assert from "node:assert/strict";
import {
  isValidActivityScores,
  rankActivityScores,
} from "../static/activity-scores.mjs";

const validScores = {
  "SITTING": 0,
  "STANDING": 0,
  "WALKING": 0,
  "USING AN OBJECT": 0,
  "LYING / RESTING": 9.8,
  "POSSIBLE FALL · REVIEW": 86.7,
  "UNCLEAR / OTHER": 3.5,
  "NO PERSON VISIBLE": 0,
};

test("accepts all eight normalized activity percentages", () => {
  assert.equal(isValidActivityScores(validScores), true);
});

test("ranks the highest measured class first", () => {
  const ranked = rankActivityScores(validScores);
  assert.equal(ranked.length, 8);
  assert.equal(ranked[0], "POSSIBLE FALL · REVIEW");
  assert.equal(ranked[1], "LYING / RESTING");
});

test("rejects missing, malformed, non-finite and out-of-range scores", () => {
  assert.equal(isValidActivityScores(null), false);
  assert.equal(isValidActivityScores({ ...validScores, "SITTING": undefined }), false);
  assert.equal(isValidActivityScores({ ...validScores, "SITTING": NaN }), false);
  assert.equal(isValidActivityScores({ ...validScores, "SITTING": 101, "STANDING": 0 }), false);
});

test("rejects scores whose total does not represent 100 percent", () => {
  assert.equal(isValidActivityScores({ ...validScores, "UNCLEAR / OTHER": 2.0 }), false);
  assert.deepEqual(rankActivityScores({ ...validScores, "UNCLEAR / OTHER": 2.0 }), []);
});

test("requires every configured activity class", () => {
  const incomplete = { ...validScores };
  delete incomplete["NO PERSON VISIBLE"];
  assert.equal(isValidActivityScores(incomplete), false);
});
