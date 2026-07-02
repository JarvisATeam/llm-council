import os
import unittest
from unittest.mock import AsyncMock, Mock, patch

import httpx

from backend import openrouter
from backend.router import active_provider, normalize_local_model, route


class MockAsyncClient:
    def __init__(self, *args, **kwargs):
        self.get = AsyncMock()
        self.post = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False


class ProviderRoutingTests(unittest.TestCase):
    def test_active_provider_uses_openrouter_only_when_key_exists(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(active_provider(), "local")

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test"}, clear=True):
            self.assertEqual(active_provider(), "openrouter")

    def test_route_and_normalize_local_models(self):
        self.assertEqual(route("chairman", provider="local"), "qwen2.5-coder:7b")
        self.assertEqual(route("cleanup", provider="local"), "phi3:latest")
        self.assertEqual(normalize_local_model("llama3.1:latest"), "llama3.1:latest")
        self.assertEqual(normalize_local_model("openai/gpt-5.1"), "qwen2.5-coder:7b")
        with patch.dict(os.environ, {"OLLAMA_DEFAULT_MODEL": "llama3.2:latest"}, clear=True):
            self.assertEqual(normalize_local_model("openai/gpt-5.1"), "llama3.2:latest")


class ProviderClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_ollama_request_and_response_handling(self):
        clients = [MockAsyncClient(), MockAsyncClient()]
        clients[0].get.return_value = Mock(status_code=200, json=Mock(return_value={"models": []}))
        clients[0].get.return_value.raise_for_status = Mock()
        clients[1].post.return_value = Mock(
            status_code=200,
            json=Mock(
                return_value={
                    "message": {"content": "local answer"},
                    "prompt_eval_count": 3,
                    "eval_count": 4,
                }
            ),
        )
        clients[1].post.return_value.raise_for_status = Mock()

        with patch.object(openrouter.httpx, "AsyncClient", side_effect=clients):
            response = await openrouter.query_ollama_model(
                "openai/gpt-5.1",
                [{"role": "user", "content": "ping"}],
            )

        self.assertIsNotNone(response)
        self.assertEqual(response["content"], "local answer")
        self.assertEqual(response["provider"], "ollama")
        self.assertEqual(response["model"], "qwen2.5-coder:7b")
        clients[1].post.assert_awaited_once()
        request_payload = clients[1].post.await_args.kwargs["json"]
        self.assertEqual(request_payload["model"], "qwen2.5-coder:7b")
        self.assertFalse(request_payload["stream"])
        self.assertEqual(request_payload["options"]["num_ctx"], 2048)
        self.assertEqual(request_payload["options"]["num_predict"], 512)

    async def test_ollama_empty_response_is_failure(self):
        clients = [MockAsyncClient(), MockAsyncClient()]
        clients[0].get.return_value = Mock(status_code=200)
        clients[0].get.return_value.raise_for_status = Mock()
        clients[1].post.return_value = Mock(status_code=200, json=Mock(return_value={"message": {}}))
        clients[1].post.return_value.raise_for_status = Mock()

        with patch.object(openrouter.httpx, "AsyncClient", side_effect=clients):
            response = await openrouter.query_ollama_model(
                "qwen2.5-coder:7b",
                [{"role": "user", "content": "ping"}],
            )

        self.assertIsNone(response)

    async def test_missing_local_provider_returns_none(self):
        client = MockAsyncClient()
        client.get.side_effect = httpx.ConnectError("connection failed")

        with patch.dict(os.environ, {}, clear=True):
            with patch.object(openrouter.httpx, "AsyncClient", return_value=client):
                response = await openrouter.query_model(
                    "qwen2.5-coder:7b",
                    [{"role": "user", "content": "ping"}],
                )

        self.assertIsNone(response)
        client.post.assert_not_called()

    async def test_openrouter_request_preserves_payload_and_headers(self):
        client = MockAsyncClient()
        client.post.return_value = Mock(
            status_code=200,
            json=Mock(
                return_value={
                    "choices": [{"message": {"content": "remote answer"}}],
                    "usage": {"total_tokens": 9},
                }
            ),
        )
        client.post.return_value.raise_for_status = Mock()

        with patch.dict(os.environ, {"OPENROUTER_API_KEY": "sk-test-secret"}, clear=True):
            with patch.object(openrouter.httpx, "AsyncClient", return_value=client):
                response = await openrouter.query_model(
                    "anthropic/claude-opus-4.7",
                    [{"role": "user", "content": "ping"}],
                )

        self.assertIsNotNone(response)
        self.assertEqual(response["content"], "remote answer")
        self.assertEqual(response["provider"], "openrouter")
        client.post.assert_awaited_once()
        kwargs = client.post.await_args.kwargs
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer sk-test-secret")
        self.assertEqual(kwargs["json"]["model"], "anthropic/claude-opus-4.7")
        self.assertEqual(kwargs["json"]["reasoning"], {"effort": "high"})
        self.assertNotIn("temperature", kwargs["json"])


if __name__ == "__main__":
    unittest.main()
