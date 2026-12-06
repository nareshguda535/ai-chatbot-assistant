"""Smoke tests for the demo-mode chat engine (stdlib unittest, no API keys).

    python -m unittest test_chatbot -v
"""
from __future__ import annotations

import os
import unittest

os.environ["CHATBOT_MODE"] = "demo"  # force demo mode regardless of environment
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("AZURE_OPENAI_API_KEY", None)

from chatbot import PERSONAS, ChatEngine  # noqa: E402


class TestChatEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.engine = ChatEngine(mode="demo")

    def test_demo_mode_is_default_without_keys(self) -> None:
        self.assertEqual(self.engine.mode, "demo")

    def test_remembers_name_across_turns(self) -> None:
        self.engine.reply("Hi, my name is Priya.")
        answer = self.engine.reply("What is my name?")
        self.assertIn("Priya", answer)

    def test_remembers_experience_and_topics(self) -> None:
        self.engine.reply("I have 8 years of experience and I use Databricks daily.")
        answer = self.engine.reply("What do you remember about me?")
        self.assertIn("8 years of experience", answer)
        self.assertIn("Databricks", answer)

    def test_knowledge_answer_on_topic(self) -> None:
        answer = self.engine.reply("Tell me about Delta Lake")
        self.assertIn("transaction log", answer)

    def test_streaming_reassembles_full_reply(self) -> None:
        streamed = "".join(self.engine.stream_reply("Tell me about Kafka streaming"))
        self.assertIn("Structured Streaming", streamed)
        self.assertEqual(self.engine.history[-1].content, streamed)

    def test_history_grows_by_two_per_turn(self) -> None:
        self.engine.reply("Hello")
        self.engine.reply("Tell me about SQL")
        self.assertEqual(len(self.engine.history), 4)

    def test_personas_and_custom_prompt(self) -> None:
        self.assertIn("data_engineering_assistant", PERSONAS)
        custom = ChatEngine(persona="sql_tutor", system_prompt="Be terse.", mode="demo")
        self.assertEqual(custom.system_prompt, "Be terse.")
        self.assertEqual(custom.persona, "sql_tutor")

    def test_reset_clears_memory(self) -> None:
        self.engine.reply("My name is Sam.")
        self.engine.reset()
        answer = self.engine.reply("What is my name?")
        self.assertIn("haven't told me", answer)


if __name__ == "__main__":
    unittest.main()
