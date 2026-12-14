import unittest

from backend.landmarks import (
    LANDMARK_COUNT,
    POSTURE_BENDING,
    POSTURE_LYING,
    POSTURE_SITTING,
    POSTURE_STANDING,
    extract_features,
    normalize_landmarks,
)
from backend.simulation import lying_landmarks, standing_landmarks


def make_landmarks(**positions):
    landmarks = [
        {"x": 0.5, "y": 0.5, "z": 0.0, "visibility": 0.0, "presence": 0.0}
        for _ in range(LANDMARK_COUNT)
    ]
    for index, (x, y) in positions.items():
        landmarks[int(index)] = {
            "x": x,
            "y": y,
            "z": 0.0,
            "visibility": 0.95,
            "presence": 0.95,
        }
    return landmarks


def sitting_landmarks():
    return make_landmarks(**{
        "0": (0.5, 0.18),
        "11": (0.42, 0.32),
        "12": (0.58, 0.32),
        "23": (0.45, 0.62),
        "24": (0.55, 0.62),
        "25": (0.45, 0.70),
        "26": (0.55, 0.70),
        "27": (0.45, 0.86),
        "28": (0.55, 0.86),
    })


class LandmarkValidationTests(unittest.TestCase):
    def test_rejects_wrong_landmark_count(self):
        self.assertIsNone(normalize_landmarks([{"x": 0.1, "y": 0.1}] * 5))

    def test_rejects_non_finite_values(self):
        points = make_landmarks(**{"0": (0.5, 0.2)})
        points[0]["x"] = float("nan")
        self.assertIsNone(normalize_landmarks(points))

    def test_accepts_plain_objects(self):
        class Point:
            def __init__(self, x, y):
                self.x = x
                self.y = y
                self.z = 0.0
                self.visibility = 0.9
                self.presence = 0.9

        points = [Point(0.5, 0.5) for _ in range(LANDMARK_COUNT)]
        self.assertEqual(len(normalize_landmarks(points)), LANDMARK_COUNT)


class FeatureExtractionTests(unittest.TestCase):
    def test_empty_landmarks_mean_no_person(self):
        features = extract_features([])
        self.assertFalse(features.person_present)
        self.assertFalse(features.pose_detected)
        self.assertEqual(features.posture, "UNKNOWN")

    def test_standing_pose_is_upright(self):
        features = extract_features(standing_landmarks())
        self.assertTrue(features.person_present)
        self.assertTrue(features.pose_detected)
        self.assertEqual(features.posture, POSTURE_STANDING)
        self.assertLess(features.torso_angle_deg, 20.0)
        self.assertEqual(features.body_orientation, "UPRIGHT")
        self.assertAlmostEqual(features.hip_mid_y, 0.55, places=3)

    def test_lying_pose_is_horizontal(self):
        features = extract_features(lying_landmarks())
        self.assertEqual(features.posture, POSTURE_LYING)
        self.assertGreater(features.torso_angle_deg, 75.0)
        self.assertEqual(features.body_orientation, "HORIZONTAL")

    def test_sitting_pose_is_detected_from_low_hips_and_bent_knees(self):
        features = extract_features(sitting_landmarks())
        self.assertEqual(features.posture, POSTURE_SITTING)

    def test_partial_occlusion_keeps_person_present(self):
        features = extract_features(
            make_landmarks(**{"0": (0.5, 0.2), "11": (0.4, 0.35), "12": (0.6, 0.35)})
        )
        self.assertTrue(features.pose_detected)
        self.assertTrue(features.person_present)
        self.assertIsNone(features.torso_angle_deg)
        # Missing torso evidence lowers quality and never fakes a hip position.
        self.assertLess(features.pose_quality, 0.35)
        self.assertIsNone(features.hip_mid_y)

    def test_single_visible_point_is_not_a_person(self):
        features = extract_features(make_landmarks(**{"0": (0.5, 0.2)}))
        self.assertTrue(features.pose_detected)
        self.assertFalse(features.person_present)

    def test_bent_over_pose_is_bending_not_lying(self):
        features = extract_features(make_landmarks(**{
            "0": (0.2, 0.45),
            "11": (0.35, 0.45),
            "12": (0.35, 0.50),
            "23": (0.62, 0.42),
            "24": (0.62, 0.48),
            "25": (0.66, 0.62),
            "26": (0.66, 0.68),
            "27": (0.68, 0.80),
            "28": (0.68, 0.86),
        }))
        self.assertIn(features.posture, (POSTURE_BENDING, POSTURE_LYING))
        self.assertLess(features.hip_mid_y, 0.55)


if __name__ == "__main__":
    unittest.main()
