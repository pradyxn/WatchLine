import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from backend.pose_gate import BufferedFrame, PoseMetrics
from backend.config import Settings
from backend.vlm_analyzer import (
    ClassScores,
    VLMAnalysisResult,
    VLMAnalyzer,
    estimate_usage_cost,
    sample_temporal_frames,
)


def make_buffer(frame_count):
    metrics = PoseMetrics(
        person_present=False,
        visible_core_count=0,
        shoulder_mid_y=None,
        hip_mid_y=None,
        centroid_x=None,
        centroid_y=None,
        torso_angle_deg=None,
        bbox_aspect_ratio=None,
        hip_vy=0.0,
    )
    return [
        BufferedFrame(
            frame_index=index,
            t_mono=index / 4,
            jpeg_bytes=b"",
            bgr_image=np.full((80, 120, 3), index % 255, dtype=np.uint8),
            metrics=metrics,
        )
        for index in range(frame_count)
    ]


class GeminiCostEstimateTests(unittest.TestCase):
    def test_estimate_includes_thinking_tokens_at_output_rate(self):
        settings = Settings(
            gemini_input_cost_per_1m=0.75,
            gemini_output_cost_per_1m=3.75,
        )
        cost, uncertain = estimate_usage_cost(1000, 500, 250, settings)
        self.assertAlmostEqual(cost, 0.0035625)
        self.assertFalse(uncertain)

    def test_missing_thinking_usage_marks_estimate_uncertain(self):
        settings = Settings(
            gemini_input_cost_per_1m=0.75,
            gemini_output_cost_per_1m=3.75,
        )
        cost, uncertain = estimate_usage_cost(1000, 500, None, settings)
        self.assertAlmostEqual(cost, 0.002625)
        self.assertTrue(uncertain)

    def test_missing_token_metadata_does_not_claim_zero_cost(self):
        settings = Settings()
        cost, uncertain = estimate_usage_cost(None, None, None, settings)
        self.assertEqual(cost, 0.0)
        self.assertTrue(uncertain)


class GeminiRequestCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_generate_content_uses_pydantic_structured_output_without_live_request(self):
        settings = Settings(
            gemini_enabled=True,
            gemini_api_key="test-only-not-a-real-api-key",
            gemini_model="gemini-3.8-flash",
        )
        analyzer = VLMAnalyzer(settings)
        parsed = VLMAnalysisResult(
            narrative_summary="TEST PERSON STANDING",
            lowering_speed_category="NONE",
            lowering_duration_sec=0.0,
            body_support_context="UNKNOWN",
            scores=ClassScores(
                sitting=0.0,
                standing=100.0,
                walking=0.0,
                using_an_object=0.0,
                lying_resting=0.0,
                possible_fall_review=0.0,
                unclear_other=0.0,
                no_person_visible=0.0,
            ),
            evidence_needs_review=False,
        )
        response = SimpleNamespace(
            parsed=parsed,
            text="",
            usage_metadata=SimpleNamespace(
                prompt_token_count=100,
                candidates_token_count=50,
                thoughts_token_count=20,
            ),
        )
        frames = make_buffer(8)

        with patch.object(analyzer.client.models, "generate_content", return_value=response) as generate:
            result = await analyzer.analyze_buffer(frames, "TEST TRIGGER")

        self.assertEqual(result.narrative, "TEST PERSON STANDING")
        self.assertEqual(result.scores_ui["STANDING"], 100.0)
        self.assertEqual(result.input_tokens, 100)
        self.assertEqual(result.output_tokens, 50)
        self.assertEqual(result.thinking_tokens, 20)
        self.assertAlmostEqual(result.call_cost_usd, 0.0003375)
        self.assertFalse(result.cost_uncertain)
        self.assertEqual(generate.call_args.kwargs["model"], "gemini-3.8-flash")
        self.assertEqual(len(generate.call_args.kwargs["contents"]), 9)
        config = generate.call_args.kwargs["config"]
        self.assertEqual(config.response_mime_type, "application/json")
        self.assertIsNotNone(config.response_schema)


class TemporalSamplerTests(unittest.TestCase):
    def test_short_buffer_selects_eight_unique_frames(self):
        frames = make_buffer(12)
        sampled = sample_temporal_frames(frames)

        self.assertEqual(len(sampled), 8)
        self.assertEqual(sampled[0][0], "-2.8S")
        self.assertEqual(sampled[-1][0], "0.0S")
        self.assertEqual(len({label for label, _ in sampled}), 8)

    def test_full_buffer_uses_fixed_temporal_window_and_preserves_input(self):
        frames = make_buffer(60)
        original_images = [frame.bgr_image.copy() for frame in frames]

        sampled = sample_temporal_frames(frames)

        self.assertEqual(len(sampled), 8)
        self.assertEqual(sampled[0][0], "-14.8S")
        self.assertEqual(sampled[-1][0], "0.0S")
        for frame, original in zip(frames, original_images):
            np.testing.assert_array_equal(frame.bgr_image, original)

    def test_fewer_than_eight_frames_waits_for_more_input(self):
        self.assertEqual(sample_temporal_frames(make_buffer(7)), [])


if __name__ == "__main__":
    unittest.main()
