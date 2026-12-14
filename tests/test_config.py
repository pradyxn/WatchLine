import unittest

from backend.config import Settings


class GeminiConfigurationTests(unittest.TestCase):
    def test_example_placeholder_is_not_a_usable_key(self):
        settings = Settings(
            gemini_enabled=True,
            gemini_api_key="your_gemini_api_key_here",
        )
        self.assertFalse(settings.gemini_key_configured)
        self.assertFalse(settings.gemini_ready)

    def test_blank_key_is_unconfigured(self):
        settings = Settings(gemini_enabled=True, gemini_api_key="   ")
        self.assertFalse(settings.gemini_ready)

    def test_non_placeholder_key_is_only_configured_not_verified(self):
        settings = Settings(
            gemini_enabled=True,
            gemini_api_key="configured-test-value",
        )
        self.assertTrue(settings.gemini_key_configured)
        self.assertTrue(settings.gemini_ready)

    def test_disabled_gemini_is_not_ready_even_with_a_key(self):
        settings = Settings(
            gemini_enabled=False,
            gemini_api_key="configured-test-value",
        )
        self.assertTrue(settings.gemini_key_configured)
        self.assertFalse(settings.gemini_ready)


class PrivacyDefaultsTests(unittest.TestCase):
    def test_default_privacy_mode_is_local_only(self):
        self.assertEqual(Settings().privacy_mode, "LOCAL_ONLY")

    def test_cloud_mode_can_be_selected_explicitly(self):
        self.assertEqual(
            Settings(privacy_mode="CLOUD_ASSISTED").privacy_mode,
            "CLOUD_ASSISTED",
        )

    def test_request_timeout_has_a_safe_default(self):
        settings = Settings()
        self.assertGreater(settings.gemini_timeout_sec, 0)
        self.assertGreaterEqual(settings.gemini_max_retries, 0)


if __name__ == "__main__":
    unittest.main()
