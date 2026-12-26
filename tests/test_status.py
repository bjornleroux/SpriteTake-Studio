from app.main import status

from setup_fakes import SetupCase


class StatusTest(SetupCase):
    def test_a_new_install_has_nothing_connected(self):
        result = status()
        self.assertFalse(result["comfy_ready"])
        self.assertFalse(result["generation_modes"]["prompt"])
        self.assertTrue(result["generation_modes"]["import"])

    def test_reports_ready_prompt_mode(self):
        self.connect()
        self.install_pack()
        result = status()
        self.assertEqual(result["inference_adapter"], "ready")
        self.assertTrue(result["generation_modes"]["prompt"])
        self.assertTrue(result["generation_modes"]["import"])


if __name__ == "__main__":
    import unittest

    unittest.main()
