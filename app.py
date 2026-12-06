"""Streamlit chat UI for the AI chatbot assistant.

    streamlit run app.py

Works with no API keys (demo mode, clearly badged in the sidebar). Set
OPENAI_API_KEY or the AZURE_OPENAI_* variables to chat with a real LLM.
"""
from __future__ import annotations

import streamlit as st

from chatbot import PERSONAS, ChatEngine

st.set_page_config(page_title="AI Chatbot Assistant", page_icon="💬")
st.title("💬 AI Chatbot Assistant")
st.caption("LangChain-powered assistant with conversation memory. "
           "Runs in demo mode when no API key is configured.")


def get_engine(persona: str, system_prompt: str) -> ChatEngine:
    """Keep one engine per (persona, prompt) in the session."""
    key = f"{persona}::{hash(system_prompt)}"
    if st.session_state.get("engine_key") != key:
        st.session_state.engine = ChatEngine(persona=persona, system_prompt=system_prompt)
        st.session_state.engine_key = key
    return st.session_state.engine


with st.sidebar:
    st.header("Configuration")
    persona = st.selectbox(
        "Persona",
        options=list(PERSONAS.keys()),
        format_func=lambda k: PERSONAS[k]["label"],
    )
    system_prompt = st.text_area(
        "System prompt (editable)", value=PERSONAS[persona]["system_prompt"], height=180
    )
    engine = get_engine(persona, system_prompt)
    if engine.mode == "demo":
        st.warning("DEMO MODE — scripted responses, no API key configured.")
    else:
        st.success("Live mode — connected to a real LLM.")
    st.write(f"Turns so far: {len(engine.history) // 2}")
    if st.button("Clear conversation"):
        engine.reset()
        st.rerun()
    if engine.history:
        transcript = "\n\n".join(
            f"**{m.role.title()}:** {m.content}" for m in engine.history
        )
        st.download_button("Download session history", transcript,
                           file_name="chat_history.md", mime="text/markdown")

for message in engine.history:
    with st.chat_message(message.role):
        st.markdown(message.content)

if prompt := st.chat_input("Ask about Databricks, Spark, SQL, interviews..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        st.write_stream(engine.stream_reply(prompt))
