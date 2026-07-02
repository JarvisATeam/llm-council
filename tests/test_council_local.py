import unittest
from unittest.mock import patch

from backend import council


class LocalCouncilTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_model_council_reuses_stage1_response(self):
        stage1 = [{"model": "qwen2.5-coder:7b", "response": "local answer"}]

        with patch.object(council, "stage1_collect_responses", return_value=stage1):
            with patch.object(council, "stage2_collect_rankings") as stage2:
                with patch.object(council, "stage3_synthesize_final") as stage3:
                    result = await council.run_full_council("ping")

        stage2.assert_not_called()
        stage3.assert_not_called()
        stage1_results, stage2_results, stage3_result, metadata = result
        self.assertEqual(stage1_results, stage1)
        self.assertEqual(stage2_results, [])
        self.assertEqual(stage3_result["model"], "qwen2.5-coder:7b")
        self.assertEqual(stage3_result["response"], "local answer")
        self.assertTrue(metadata["single_model_council"])


if __name__ == "__main__":
    unittest.main()
