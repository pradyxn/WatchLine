import unittest

from backend.activity import (
    ACTIVITY_LABELS,
    ActivityBuffer,
    classify_features_sequence,
    normalize_scores,
)
from backend.landmarks import extract_features
from backend.simulation import build_fall_sequence, lying_landmarks, standing_landmarks


def sequence_from_landmarks(items):
    return [(t, extract_features(landmarks)) for t, landmarks in items]


def standing_run(start=100.0, seconds=4.0, step=0.25):
    items = []
    t = 0.0
    while t < seconds:
        items.append((start + t, standing_landmarks()))
        t += step
    return items


class ScoreNormalizationTests(unittest.TestCase):
    def test_scores_are_finite_and_sum_to_one_hundred(self):
        for raw in (
            {label: 1.0 for label in ACTIVITY_LABELS},
            {"NO PERSON VISIBLE": 100.0},
            {"SITTING": 250.0, "STANDING": -30.0},
            {label: float("nan") for label in ACTIVITY_LABELS},
        ):
            scores = normalize_scores(raw)
            self.assertEqual(set(scores), set(ACTIVITY_LABELS))
            self.assertAlmostEqual(sum(scores.values()), 100.0, places=1)
            for value in scores.values():
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 100.0)

    def test_empty_input_falls_back_to_unclear(self):
        scores = normalize_scores({})
        self.assertEqual(scores["UNCLEAR / OTHER"], 100.0)


class PresenceTests(unittest.TestCase):
    def test_no_landmarks_reports_no_person_at_one_hundred(self):
        result = classify_features_sequence([])
        self.assertFalse(result.person_present)
        self.assertEqual(result.activity_scores["NO PERSON VISIBLE"], 100.0)
        self.assertEqual(result.classifier_status, "NO_PERSON")
        self.assertEqual(result.dominant_activity, "NO PERSON VISIBLE")

    def test_person_present_sets_no_person_visible_to_zero(self):
        result = classify_features_sequence(sequence_from_landmarks(standing_run()))
        self.assertTrue(result.person_present)
        self.assertEqual(result.activity_scores["NO PERSON VISIBLE"], 0.0)
        self.assertAlmostEqual(sum(result.activity_scores.values()), 100.0, places=1)

    def test_losing_the_person_clears_previous_activity(self):
        buffer = ActivityBuffer()
        for t, features in sequence_from_landmarks(standing_run()):
            buffer.add(t, features)
        buffer.add(104.0, extract_features([]))
        result = buffer.classify()
        self.assertEqual(result.classifier_status, "NO_PERSON")
        self.assertEqual(result.activity_scores["NO PERSON VISIBLE"], 100.0)


class ActivityClassificationTests(unittest.TestCase):
    def test_standing_is_dominant(self):
        result = classify_features_sequence(sequence_from_landmarks(standing_run()))
        self.assertEqual(result.dominant_activity, "STANDING")
        self.assertGreaterEqual(result.activity_scores["STANDING"], 60.0)
        self.assertEqual(result.classifier_status, "OK")

    def test_walking_is_detected_from_horizontal_displacement(self):
        items = []
        for index in range(16):
            t = index * 0.25
            landmarks = standing_landmarks()
            shift = 0.02 * index
            for point in landmarks:
                if point["visibility"] > 0:
                    point["x"] += shift
            items.append((100.0 + t, landmarks))
        result = classify_features_sequence(sequence_from_landmarks(items))
        self.assertEqual(result.dominant_activity, "WALKING")
        self.assertTrue(result.diagnostics["walking_detected"])

    def test_sitting_is_detected(self):
        landmarks = standing_landmarks()
        # Lower the hips toward the knees, then keep the pose stable.
        for index in (23, 24):
            landmarks[index]["y"] = 0.62
        for index in (25, 26):
            landmarks[index]["y"] = 0.70
        items = [(100.0 + i * 0.25, landmarks) for i in range(12)]
        result = classify_features_sequence(sequence_from_landmarks(items))
        self.assertEqual(result.dominant_activity, "SITTING")

    def test_warming_up_before_enough_samples(self):
        items = sequence_from_landmarks(standing_run(seconds=0.5))
        result = classify_features_sequence(items)
        self.assertEqual(result.classifier_status, "WARMING_UP")

    def test_lying_without_descent_is_not_a_fall(self):
        items = [(100.0 + i * 0.25, lying_landmarks()) for i in range(16)]
        result = classify_features_sequence(sequence_from_landmarks(items))
        self.assertEqual(result.dominant_activity, "LYING / RESTING")
        self.assertLess(result.fall_score, 45.0)

    def test_rapid_collapse_raises_a_possible_fall(self):
        sequence = build_fall_sequence(100.0, descent_duration=0.5)
        result = classify_features_sequence(sequence_from_landmarks(sequence))
        self.assertEqual(result.dominant_activity, "POSSIBLE FALL · REVIEW")
        self.assertGreaterEqual(result.fall_score, 75.0)
        self.assertEqual(result.posture, "LYING")

    def test_medium_descent_needs_review(self):
        sequence = build_fall_sequence(100.0, descent_duration=1.25)
        result = classify_features_sequence(sequence_from_landmarks(sequence))
        self.assertGreaterEqual(result.fall_score, 45.0)
        self.assertLess(result.fall_score, 75.0)

    def test_slow_controlled_lowering_stays_monitoring(self):
        sequence = build_fall_sequence(100.0, descent_duration=4.0)
        result = classify_features_sequence(sequence_from_landmarks(sequence))
        self.assertLess(result.fall_score, 45.0)
        self.assertIn(result.dominant_activity, ("LYING / RESTING", "POSSIBLE FALL · REVIEW"))

    def test_recovery_to_standing_drops_the_fall_score(self):
        items = [(100.0 + i * 0.25, lying_landmarks()) for i in range(8)]
        items += [(102.0 + i * 0.25, standing_landmarks()) for i in range(8)]
        result = classify_features_sequence(sequence_from_landmarks(items))
        self.assertTrue(result.diagnostics["recovered"])
        self.assertLess(result.fall_score, 20.0)
        self.assertGreaterEqual(result.activity_scores["STANDING"], 50.0)

    def test_buffer_is_bounded(self):
        buffer = ActivityBuffer(maxlen=10)
        for t, features in sequence_from_landmarks(standing_run(seconds=20.0)):
            buffer.add(t, features)
        self.assertEqual(len(buffer), 10)

    def test_buffer_reset_clears_history(self):
        buffer = ActivityBuffer()
        for t, features in sequence_from_landmarks(standing_run()):
            buffer.add(t, features)
        buffer.reset()
        self.assertEqual(len(buffer), 0)
        self.assertEqual(buffer.classify().classifier_status, "NO_PERSON")


if __name__ == "__main__":
    unittest.main()
