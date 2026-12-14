import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from backend.activity import TimedSample
from backend.config import Settings
from backend.landmarks import extract_features
from backend.simulation import standing_landmarks
from backend.vlm_analyzer import (
    ClassScores,
    GeminiAnalysisError,
    VLMAnalysisResult,
    VLMAnalyzer,
    build_landmark_series,
    estimate_usage_cost,
)


def make_samples(count=8):
    features = extract_features(standing_landmarks())
    return [TimedSample(t=100.0 + index * 0.25, features=features) for index in range(count)]


def parsed_analysis(standing=100.0):
    return VLMAnalysisResult(
        narrative_summary="TEST PERSON STANDING",
        lowering_speed_category="NONE",
        lowering_duration_sec=0.0,
        body_support_context="UNKNOWN",
        scores=ClassScores(
            sitting=0.0,
            standing=standing,
            walking=0.0,
            using_an_object=0.0,
            lying_resting=0.0,
            possible_fall_review=0.0,
            unclear_other=0.0,
            no_person_visible=0.0,
        ),
        evidence_needs_review=False,
    )


def response_for(parsed, error=None):
    return SimpleNamespace(
        parsed=parsed,
        text="",
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=50,
            thoughts_token_count=20,
        ),
    )


class GeminiCostEstimateTests(unittest.TestCase):
    def test_estimate_includes_thinking_tokens_at_output_rate(self):
        settings = Settings(gemini_input_cost_per_1m=0.75, gemini_output_cost_per_1m=3.75)
        cost, uncertain = estimate_usage_cost(1000, 500, 250, settings)
        self.assertAlmostEqual(cost, 0.0035625)
        self.assertFalse(uncertain)

    def test_missing_thinking_usage_marks_estimate_uncertain(self):
        settings = Settings(gemini_input_cost_per_1m=0.75, gemini_output_cost_per_1m=3.75)
        cost, uncertain = estimate_usage_cost(1000, 500, None, settings)
        self.assertAlmostEqual(cost, 0.002625)
        self.assertTrue(uncertain)

    def test_missing_token_metadata_does_not_claim_zero_cost(self):
        cost, uncertain = estimate_usage_cost(None, None, None, Settings())
        self.assertEqual(cost, 0.0)
        self.assertTrue(uncertain)


class LandmarkSeriesTests(unittest.TestCase):
    def test_series_is_bounded_and_contains_no_image_data(self):
        series = build_landmark_series(make_samples(40))
        self.assertEqual(len(series), 8)
        self.assertEqual(series[-1]["t_rel_sec"], 0.0)
        for entry in series:
            self.assertNotIn("image", entry)
            self.assertNotIn("jpeg", entry)
            self.assertIn("posture", entry)

    def test_empty_series_returns_empty_list(self):
        self.assertEqual(build_landmark_series([]), [])


class GeminiRequestCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    def analyzer(self, **overrides):
        values = {
            "gemini_enabled": True,
            "gemini_api_key": "test-only-not-a-real-api-key",
            "gemini_model": "gemini-3.8-flash",
            "gemini_max_retries": 0,
        }
        values.update(overrides)
        return VLMAnalyzer(Settings(**values))

    async def test_generate_content_uses_pydantic_structured_output(self):
        analyzer = self.analyzer()
        response = response_for(parsed_analysis())

        with patch.object(
            analyzer.client.models, "generate_content", return_value=response
        ) as generate:
            result = await analyzer.analyze_landmarks(make_samples(), "TEST TRIGGER")

        self.assertEqual(result.narrative, "TEST PERSON STANDING")
        self.assertEqual(result.scores_ui["STANDING"], 100.0)
        self.assertAlmostEqual(sum(result.scores_ui.values()), 100.0, places=1)
        self.assertEqual(result.input_tokens, 100)
        self.assertEqual(result.output_tokens, 50)
        self.assertEqual(result.thinking_tokens, 20)
        self.assertAlmostEqual(result.call_cost_usd, 0.0003375)
        self.assertFalse(result.cost_uncertain)

        kwargs = generate.call_args.kwargs
        self.assertEqual(kwargs["model"], "gemini-3.8-flash")
        self.assertEqual(len(kwargs["contents"]), 1)
        self.assertEqual(kwargs["config"].response_mime_type, "application/json")
        self.assertIsNotNone(kwargs["config"].response_schema)

    async def test_disabled_gemini_never_calls_the_api(self):
        analyzer = VLMAnalyzer(Settings(gemini_enabled=False, gemini_api_key=""))
        with self.assertRaises(GeminiAnalysisError) as raised:
            await analyzer.analyze_landmarks(make_samples(), "TEST")
        self.assertEqual(raised.exception.code, "DISABLED")

    async def test_unconfigured_key_fails_with_a_stable_code(self):
        analyzer = VLMAnalyzer(Settings(gemini_enabled=True, gemini_api_key=""))
        with self.assertRaises(GeminiAnalysisError) as raised:
            await analyzer.analyze_landmarks(make_samples(), "TEST")
        self.assertEqual(raised.exception.code, "UNCONFIGURED")

    async def test_rate_limit_error_is_mapped(self):
        analyzer = self.analyzer()
        with patch.object(
            analyzer.client.models,
            "generate_content",
            side_effect=RuntimeError("429 resource exhausted"),
        ):
            with self.assertRaises(GeminiAnalysisError) as raised:
                await analyzer.analyze_landmarks(make_samples(), "TEST")
        self.assertEqual(raised.exception.code, "RATE_LIMIT")

    async def test_service_unavailable_error_is_mapped(self):
        analyzer = self.analyzer()
        with patch.object(
            analyzer.client.models,
            "generate_content",
            side_effect=RuntimeError("503 service unavailable"),
        ):
            with self.assertRaises(GeminiAnalysisError) as raised:
                await analyzer.analyze_landmarks(make_samples(), "TEST")
        self.assertEqual(raised.exception.code, "SERVICE_UNAVAILABLE")

    async def test_invalid_structured_response_is_rejected(self):
        analyzer = self.analyzer()
        response = SimpleNamespace(parsed=None, text="{not json", usage_metadata=None)
        with patch.object(analyzer.client.models, "generate_content", return_value=response):
            with self.assertRaises(GeminiAnalysisError) as raised:
                await analyzer.analyze_landmarks(make_samples(), "TEST")
        self.assertEqual(raised.exception.code, "INVALID_RESPONSE")

    async def test_transient_failure_is_retried_once(self):
        analyzer = self.analyzer(gemini_max_retries=1)
        with patch.object(
            analyzer.client.models,
            "generate_content",
            side_effect=[RuntimeError("503 unavailable"), response_for(parsed_analysis())],
        ) as generate:
            with patch("backend.vlm_analyzer.asyncio.sleep", new=AsyncMock(return_value=None)):
                result = await analyzer.analyze_landmarks(make_samples(), "TEST")
        self.assertEqual(result.scores_ui["STANDING"], 100.0)
        self.assertEqual(generate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
