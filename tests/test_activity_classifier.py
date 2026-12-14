import unittest

from backend.activity_classifier import (
    LYING,
    NO_PERSON,
    POSSIBLE_FALL,
    SITTING,
    STANDING,
    UNCLEAR,
    WALKING,
    classify_activity,
)
from backend.pose_gate import PoseMetrics


def metrics(
    *,
    person=True,
    torso=5.0,
    hip_angle=170.0,
    knee_angle=170.0,
    hip_y=0.6,
    hip_vy=0.0,
    centroid_x=0.5,
    centroid_y=0.5,
    aspect=1.8,
    lower=True,
    visible=7,
):
    return PoseMetrics(
        person_present=person,
        visible_core_count=visible,
        shoulder_mid_y=0.3 if person else None,
        hip_mid_y=hip_y if person else None,
        centroid_x=centroid_x if person else None,
        centroid_y=centroid_y if person else None,
        torso_angle_deg=torso if person else None,
        bbox_aspect_ratio=aspect if person else None,
        hip_vy=hip_vy,
        hip_angle_deg=hip_angle if person else None,
        knee_angle_deg=knee_angle if person else None,
        lower_body_visible=lower if person else False,
    )


class ActivityClassifierTests(unittest.TestCase):
    def assert_valid_scores(self, result):
        self.assertEqual(len(result.scores), 8)
        self.assertTrue(all(0.0 <= value <= 100.0 for value in result.scores.values()))
        self.assertAlmostEqual(sum(result.scores.values()), 100.0, places=1)

    def test_no_person_is_one_hundred_percent_no_person(self):
        result = classify_activity([(1.0, metrics(person=False))])
        self.assertEqual(result.dominant_activity, NO_PERSON)
        self.assertEqual(result.scores[NO_PERSON], 100.0)
        self.assert_valid_scores(result)

    def test_partial_upper_body_is_unclear_not_no_person(self):
        result = classify_activity([(1.0, metrics(lower=False, visible=3))])
        self.assertEqual(result.dominant_activity, UNCLEAR)
        self.assertEqual(result.classifier_status, "PARTIAL_POSE")
        self.assertEqual(result.scores[NO_PERSON], 0.0)
        self.assertEqual(result.scores[UNCLEAR], 100.0)
        self.assert_valid_scores(result)

    def test_standing_requires_upright_torso_and_extended_joints(self):
        history = [
            (index * 0.25, metrics(torso=4, hip_angle=171, knee_angle=174))
            for index in range(6)
        ]
        result = classify_activity(history)
        self.assertEqual(result.dominant_activity, STANDING)
        self.assertGreaterEqual(result.scores[STANDING], 76.0)
        self.assert_valid_scores(result)

    def test_sitting_uses_bent_hip_and_knee_angles(self):
        history = [
            (index * 0.25, metrics(torso=12, hip_angle=98, knee_angle=92, aspect=1.3))
            for index in range(6)
        ]
        result = classify_activity(history)
        self.assertEqual(result.dominant_activity, SITTING)
        self.assertGreaterEqual(result.scores[SITTING], 76.0)
        self.assert_valid_scores(result)

    def test_walking_requires_centroid_travel_and_knee_flexion(self):
        history = [
            (
                index * 0.25,
                metrics(
                    torso=8,
                    hip_angle=150,
                    knee_angle=132,
                    centroid_x=0.42 + index * 0.025,
                ),
            )
            for index in range(6)
        ]
        result = classify_activity(history)
        self.assertEqual(result.dominant_activity, WALKING)
        self.assert_valid_scores(result)

    def test_stable_horizontal_pose_is_lying_not_automatically_a_fall(self):
        history = [
            (index * 0.25, metrics(torso=78, hip_angle=160, knee_angle=166, aspect=0.8))
            for index in range(7)
        ]
        result = classify_activity(history)
        self.assertEqual(result.dominant_activity, LYING)
        self.assertEqual(result.scores[POSSIBLE_FALL], 0.0)
        self.assert_valid_scores(result)

    def test_rapid_descent_followed_by_horizontal_pose_is_possible_fall(self):
        history = [
            (0.0, metrics(torso=5, hip_angle=170, knee_angle=170, hip_y=0.48)),
            (0.25, metrics(torso=32, hip_angle=155, knee_angle=155, hip_y=0.57, hip_vy=0.36)),
            (0.5, metrics(torso=76, hip_angle=160, knee_angle=165, hip_y=0.70, hip_vy=0.52, aspect=0.8)),
            (0.75, metrics(torso=78, hip_angle=160, knee_angle=165, hip_y=0.71, aspect=0.8)),
        ]
        result = classify_activity(history)
        self.assertEqual(result.dominant_activity, POSSIBLE_FALL)
        self.assertGreaterEqual(result.scores[POSSIBLE_FALL], 72.0)
        self.assert_valid_scores(result)

    def test_pose_only_cannot_claim_object_use(self):
        result = classify_activity([(1.0, metrics(torso=8, hip_angle=130, knee_angle=140))])
        self.assertEqual(result.dominant_activity, UNCLEAR)
        self.assertEqual(result.scores["USING AN OBJECT"], 0.0)
        self.assert_valid_scores(result)


if __name__ == "__main__":
    unittest.main()
