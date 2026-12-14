import unittest

from backend.config import Settings
from backend.multi_provider import (
    ProviderRouter,
    ProviderRouterError,
    _landmark_prompt,
    _parse_json_object,
)
from backend.vlm_analyzer import VLMAnalysisResult


class ProviderRouterTests(unittest.IsolatedAsyncioTestCase):
    def test_no_provider_is_available_without_free_tier_confirmation(self):
        settings = Settings(
            _env_file=None,
            groq_api_key="test-key",
            groq_free_tier_only=False,
            gemini_enabled=True,
            gemini_api_key="test-key",
            gemini_free_tier_only=False,
        )
        router = ProviderRouter(settings)
        self.assertEqual(router.available_providers(), [])

    def test_configured_order_is_respected(self):
        settings = Settings(
            _env_file=None,
            ai_provider_order="gemini,groq",
            groq_api_key="test-key",
            groq_free_tier_only=True,
            gemini_enabled=True,
            gemini_api_key="test-key",
            gemini_free_tier_only=True,
        )
        router = ProviderRouter(settings)
        self.assertEqual(router.available_providers(), ["GEMINI", "GROQ"])

    def test_cloudflare_requires_account_and_token(self):
        settings = Settings(
            _env_file=None,
            cloudflare_account_id="account",
            cloudflare_api_token="",
            cloudflare_free_tier_only=True,
        )
        router = ProviderRouter(settings)
        self.assertNotIn("CLOUDFLARE", router.available_providers())

    async def test_no_provider_raises_a_stable_code(self):
        router = ProviderRouter(Settings(_env_file=None))
        with self.assertRaises(ProviderRouterError) as context:
            await router.analyze_landmarks([], "POSSIBLE FALL")
        self.assertEqual(context.exception.code, "NO_LANDMARKS")

    def test_prompt_contains_landmarks_and_no_image_instruction(self):
        prompt = _landmark_prompt("POSSIBLE FALL", [{"posture": "STANDING"}])
        self.assertIn("POSE LANDMARK TELEMETRY", prompt)
        self.assertIn("no images", prompt)
        self.assertNotIn("base64", prompt)
        self.assertNotIn("image_url", prompt)

    def test_provider_json_is_parsed_and_validated(self):
        text = (
            '{"narrative_summary":"standing","lowering_speed_category":"NONE",'
            '"lowering_duration_sec":0,"body_support_context":"UNKNOWN",'
            '"scores":{"sitting":0,"standing":100,"walking":0,"using_an_object":0,'
            '"lying_resting":0,"possible_fall_review":0,"unclear_other":0,'
            '"no_person_visible":0},"evidence_needs_review":false}'
        )
        parsed = _parse_json_object(text)
        self.assertIsInstance(parsed, VLMAnalysisResult)
        self.assertEqual(parsed.scores.standing, 100)

    def test_empty_provider_response_is_rejected(self):
        with self.assertRaises(ValueError):
            _parse_json_object("   ")


if __name__ == "__main__":
    unittest.main()
