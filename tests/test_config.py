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


if __name__ == "__main__":
    unittest.main()
