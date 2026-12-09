"""Focused regression tests for deterministic-first BlackBox queries."""

from __future__ import annotations

import unittest
from unittest.mock import MagicMock, patch

from blackbox import nl_query
from utils.llm_client import LLMConfig


_CONTEXT = """=== CogniOS BlackBox Crash Report ===

Window: last 30 minutes | Total telemetry rows: 12

--- Metric Trends ---
CPU: 18.0% -> 87.0% (rising)

--- Event Chain (what happened, in order) ---
T-4s CPU spike: 87.0%

--- Crash Signal ---
Heartbeat gap: 8.0s (daemon stopped unexpectedly).
"""


class TestBlackBoxDeterministicQuery(unittest.TestCase):
    def setUp(self):
        nl_query._chat_history.clear()

    def tearDown(self):
        nl_query._chat_history.clear()

    def test_offline_query_returns_replay_evidence_without_provider(self):
        offline = LLMConfig(provider_order=())
        with (
            patch.object(nl_query, "build_llm_context", return_value=_CONTEXT),
            patch.object(
                nl_query.LLMConfig,
                "from_environment",
                return_value=offline,
            ),
        ):
            response = nl_query.query_telemetry(
                "Why did CPU spike before the crash?",
                conn=MagicMock(),
                stream=False,
            )

        self.assertIn("BlackBox telemetry evidence", response)
        self.assertIn("CPU: 18.0% -> 87.0%", response)
        self.assertIn("Heartbeat gap: 8.0s", response)
        self.assertEqual(len(nl_query._chat_history), 2)
        self.assertTrue(
            all(
                "CogniOS BlackBox Crash Report" not in message["content"]
                for message in nl_query._chat_history
            )
        )

    def test_configured_provider_only_polishes_deterministic_replay(self):
        captured = {}

        def fake_generate(prompt, **kwargs):
            captured["prompt"] = prompt
            captured.update(kwargs)
            return "CPU rose from 18.0% to 87.0% before the heartbeat gap."

        with (
            patch.object(nl_query, "build_llm_context", return_value=_CONTEXT),
            patch.object(nl_query, "generate_text", side_effect=fake_generate),
        ):
            response = nl_query.query_telemetry(
                "Explain the CPU crash timeline",
                conn=MagicMock(),
                stream=False,
            )

        self.assertEqual(
            response,
            "CPU rose from 18.0% to 87.0% before the heartbeat gap.",
        )
        self.assertIn("Deterministic Replay", captured["prompt"])
        self.assertIn("CPU: 18.0% -> 87.0%", captured["prompt"])
        self.assertIn("CPU: 18.0% -> 87.0%", captured["offline_fallback"])

    def test_zero_rows_is_explicit_and_off_topic_still_refuses_early(self):
        zero_rows = _CONTEXT.replace("Total telemetry rows: 12", "Total telemetry rows: 0")
        deterministic = nl_query._build_deterministic_response(
            "Why did the system crash?", zero_rows
        )
        self.assertIn("Insufficient telemetry rows", deterministic)

        with (
            patch.object(nl_query, "build_llm_context") as build_context,
            patch.object(nl_query, "generate_text") as generate,
        ):
            refusal = nl_query.query_telemetry(
                "Write a poem about cats", conn=MagicMock(), stream=False
            )
        self.assertIn("cannot answer questions outside this domain", refusal)
        build_context.assert_not_called()
        generate.assert_not_called()

    def test_legacy_explicit_groq_arguments_use_shared_client_config(self):
        base = LLMConfig(provider_order=())
        oversized_history = [
            {"role": "user", "content": f"message {index}"}
            for index in range(14)
        ]
        with (
            patch.object(
                nl_query.LLMConfig,
                "from_environment",
                return_value=base,
            ),
            patch.object(
                nl_query,
                "generate_text",
                return_value="CPU remained stable at 21.0%.",
            ) as generate,
        ):
            response = nl_query.ask_groq(
                "latest CPU state",
                model="llama-3.1-8b-instant",
                api_key="gsk_test",
                history=oversized_history,
                stream=False,
            )

        self.assertEqual(response, "CPU remained stable at 21.0%.")
        kwargs = generate.call_args.kwargs
        self.assertEqual(kwargs["config"].provider_order, ("groq",))
        self.assertEqual(kwargs["config"].groq_api_key, "gsk_test")
        self.assertEqual(kwargs["config"].groq_model, "llama-3.1-8b-instant")
        prompt = generate.call_args.args[0]
        self.assertNotIn("message 3", prompt)
        self.assertIn("message 4", prompt)
        self.assertIn("latest CPU state", prompt)


if __name__ == "__main__":
    unittest.main()
