import os
import types
import unittest
from unittest.mock import MagicMock, patch

from utils.llm_client import LLMConfig, generate_text, polish_text


class TestSharedLLMClient(unittest.TestCase):
    def test_environment_resolution_preserves_existing_aliases(self):
        fake_config = types.SimpleNamespace(
            GROQ_API_KEY="config-groq",
            GROQ_MODEL="config-model",
            GEMINI_API_KEY="config-gemini",
            GEMINI_MODEL="gemini-config",
            OLLAMA_MODEL="local-config",
        )
        env = {
            "GROQ_API_KEY": "env-groq",
            "GEMMA_API_KEY": "env-gemini",
            "GEMMA_MODEL": "gemma-env",
            "OLLAMA_HOST": "127.0.0.1:11500",
        }
        with patch.dict(os.environ, env, clear=True):
            resolved = LLMConfig.from_environment(fake_config, provider_order=("ollama", "groq"))

        self.assertEqual(resolved.groq_api_key, "env-groq")
        self.assertEqual(resolved.gemini_api_key, "env-gemini")
        self.assertEqual(resolved.gemini_model, "gemma-env")
        self.assertEqual(resolved.ollama_url, "http://127.0.0.1:11500/api/generate")
        self.assertTrue(resolved.ollama_enabled)
        self.assertEqual(resolved.provider_order, ("ollama", "groq"))

    def test_placeholder_keys_are_treated_as_unconfigured(self):
        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "your_groq_api_key_here", "GEMINI_API_KEY": "your_api_key_here"},
            clear=True,
        ):
            resolved = LLMConfig.from_environment()
        self.assertEqual(resolved.groq_api_key, "")
        self.assertEqual(resolved.gemini_api_key, "")

    def test_importing_module_does_not_import_optional_sdks(self):
        config = LLMConfig(provider_order=())
        with patch("utils.llm_client.importlib.import_module") as importer:
            self.assertEqual(generate_text("hello", config=config, offline_fallback="offline"), "offline")
        importer.assert_not_called()

    def test_unconfigured_ollama_does_not_touch_localhost(self):
        config = LLMConfig(provider_order=("ollama",))
        with patch("utils.llm_client.urllib_request.urlopen") as urlopen:
            result = generate_text("hello", config=config, offline_fallback="offline")
        self.assertEqual(result, "offline")
        urlopen.assert_not_called()

    def test_missing_optional_sdk_falls_back_without_retrying(self):
        config = LLMConfig(provider_order=("groq", "gemini"), groq_api_key="gsk_test", gemini_api_key="gem_test")
        with patch("utils.llm_client.time.sleep") as sleeper, \
                patch("utils.llm_client.importlib.import_module", side_effect=ImportError("not installed")) as importer:
            self.assertEqual(generate_text("hello", config=config, offline_fallback="offline"), "offline")
        self.assertEqual(importer.call_count, 2)  # one try per provider
        sleeper.assert_not_called()

    def test_groq_is_selected_first_and_returns_clean_text(self):
        completion = types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="  answer  "))]
        )
        create = MagicMock(return_value=completion)
        groq_module = types.SimpleNamespace(
            Groq=MagicMock(
                return_value=types.SimpleNamespace(
                    chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create))
                )
            )
        )
        config = LLMConfig(groq_api_key="secret", provider_order=("groq",))
        with patch("utils.llm_client.importlib.import_module", return_value=groq_module):
            result = generate_text("question", system_prompt="system", config=config, response_json=True)

        self.assertEqual(result, "answer")
        kwargs = create.call_args.kwargs
        self.assertEqual(kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(kwargs["messages"][0], {"role": "system", "content": "system"})

    def test_provider_failure_falls_through_to_offline_callable(self):
        config = LLMConfig(groq_api_key="secret", provider_order=("groq",))
        broken_module = types.SimpleNamespace(Groq=MagicMock(side_effect=RuntimeError("offline")))
        with patch("utils.llm_client.importlib.import_module", return_value=broken_module):
            result = generate_text(
                " original prompt ",
                config=config,
                offline_fallback=lambda prompt: f"fallback:{prompt}",
            )
        self.assertEqual(result, "fallback:original prompt")

    def test_gemini_uses_lazy_sdk_and_json_configuration(self):
        generate_content = MagicMock(return_value=types.SimpleNamespace(text=" gemini answer "))
        genai_module = types.SimpleNamespace(
            Client=MagicMock(
                return_value=types.SimpleNamespace(
                    models=types.SimpleNamespace(generate_content=generate_content)
                )
            )
        )
        types_module = types.SimpleNamespace(
            HttpOptions=MagicMock(return_value="http-options"),
            GenerateContentConfig=MagicMock(return_value="generation-config"),
        )
        config = LLMConfig(
            gemini_api_key="secret",
            gemini_model="gemini-test",
            provider_order=("gemini",),
        )

        def import_module(name):
            return genai_module if name == "google.genai" else types_module

        with patch("utils.llm_client.importlib.import_module", side_effect=import_module):
            result = generate_text("question", config=config, response_json=True)

        self.assertEqual(result, "gemini answer")
        self.assertEqual(generate_content.call_args.kwargs["model"], "gemini-test")
        options = types_module.GenerateContentConfig.call_args.kwargs
        self.assertEqual(options["response_mime_type"], "application/json")

    def test_ollama_payload_uses_configured_timeout_and_model(self):
        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"response":" local answer "}'
        config = LLMConfig(
            provider_order=("ollama",),
            ollama_url="http://localhost:11434/api/generate",
            ollama_model="custom-local",
            ollama_enabled=True,
            timeout_seconds=2.5,
        )
        with patch("utils.llm_client.urllib_request.urlopen", return_value=response) as urlopen:
            result = generate_text("question", config=config, response_json=True)
        self.assertEqual(result, "local answer")
        request = urlopen.call_args.args[0]
        payload = request.data.decode("utf-8")
        self.assertIn('"model": "custom-local"', payload)
        self.assertIn('"format": "json"', payload)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 2.5)

    def test_polish_text_is_identity_preserving_offline(self):
        config = LLMConfig(provider_order=())
        self.assertEqual(polish_text("  Keep this text.  ", config=config), "Keep this text.")
        self.assertEqual(polish_text("   ", config=config), "")


if __name__ == "__main__":
    unittest.main()
