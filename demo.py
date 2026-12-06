"""CLI demo for the chatbot — runs with no API keys and no installs.

    python demo.py              # scripted conversation showing memory at work
    python demo.py --interactive
"""
from __future__ import annotations

import argparse
import sys
import time

from chatbot import ChatEngine

SCRIPT = [
    "Hi! My name is Alex and I have 6 years of experience.",
    "How should I prepare for a Databricks interview?",
    "What is my name?",
    "Can you give me a study plan roadmap?",
    "What do you remember about me?",
    "Thanks, bye!",
]


def print_stream(engine: ChatEngine, text: str, fast: bool) -> None:
    sys.stdout.write("Assistant: ")
    for chunk in engine.stream_reply(text):
        sys.stdout.write(chunk)
        sys.stdout.flush()
        if not fast:
            time.sleep(0.01)
    print("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--fast", action="store_true", help="no typing effect")
    args = parser.parse_args()

    engine = ChatEngine()
    print(f"=== AI Chatbot demo (mode: {engine.mode}, persona: {engine.persona}) ===")
    if engine.mode == "demo":
        print("[Demo mode: scripted responses with real conversation memory. "
              "Set OPENAI_API_KEY or AZURE_OPENAI_* for a live LLM.]\n")

    if args.interactive:
        print("Type 'quit' to exit.\n")
        while True:
            try:
                text = input("You: ").strip()
            except EOFError:
                break
            if text.lower() in {"quit", "exit"}:
                break
            if text:
                print_stream(engine, text, fast=True)
    else:
        for line in SCRIPT:
            print(f"You: {line}")
            print_stream(engine, line, fast=args.fast)
    print(f"Session history: {len(engine.history)} messages "
          f"({len(engine.history) // 2} turns).")


if __name__ == "__main__":
    main()
