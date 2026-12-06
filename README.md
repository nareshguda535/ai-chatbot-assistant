# AI Chatbot Assistant — LangChain + Streamlit

A conversational AI assistant with conversation memory, a configurable
persona/system prompt, streaming-style responses and downloadable session
history. The default persona is a **data-engineering knowledge & career
assistant**; SQL Tutor and Interview Coach personas are built in, and the
system prompt is editable live in the UI.

## What it demonstrates

- A clean, UI-agnostic chat engine (`chatbot.py`) driven by both a Streamlit
  app and a CLI — same memory, same replies
- Conversation memory that actually does something: facts the user shares
  (name, years of experience, topics discussed) are extracted, stored, and
  used in later turns in *both* modes (in live mode the full history is also
  passed to the LLM as context)
- Streaming-style responses (`st.write_stream` over a word-by-word generator)
- Persona/configuration management: switch persona or edit the system prompt
  in the sidebar; the engine rebuilds without losing the app
- **Demo mode with no API keys:** a deterministic scripted responder with real
  memory, clearly badged in the UI and labelled in CLI output. Set
  `OPENAI_API_KEY` or the `AZURE_OPENAI_*` variables and the same app answers
  with a real LangChain chat model (OpenAI or Azure OpenAI); if the live call
  fails, it falls back to the demo responder instead of erroring

## Tech stack

Python · Streamlit · LangChain (`langchain-openai`) · OpenAI / Azure OpenAI

## Architecture

```mermaid
flowchart LR
    UI[Streamlit app.py<br/>or CLI demo.py] --> ENG[ChatEngine]
    ENG --> MEM[(ConversationMemory<br/>history + facts + topics)]
    ENG -->|demo mode| MOCK[DemoResponder<br/>scripted, memory-aware]
    ENG -->|live mode| LLM[LangChain ChatOpenAI /<br/>AzureChatOpenAI]
    CFG[Sidebar: persona +<br/>system prompt] --> ENG
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # only needed for the Streamlit UI / live mode
cp .env.example .env              # only for live mode; add your own key
```

## Run the demo

```bash
python demo.py                # CLI scripted conversation — no installs, no keys
python demo.py --interactive  # chat with it in your terminal
streamlit run app.py          # full chat UI
python -m unittest test_chatbot -v   # smoke tests (demo mode, memory, streaming)
```

## Sample conversations (demo mode, memory across turns)

```
You: Hi! My name is Alex and I have 6 years of experience.
Assistant: Hello, Alex! Nice to meet you — 6 years of experience, noted.
  I'm your data-engineering assistant (running in demo mode with scripted
  answers). Ask me about Databricks, Spark, SQL, streaming, or interview
  preparation.

You: How should I prepare for a Databricks interview?
Assistant: Here's a focused 2-week plan with 6 years of experience, built
  around your level:
  Days 1-3: Spark internals — shuffles, skew, partitioning...
  Days 4-6: Delta Lake + medallion design; build a bronze/silver/gold
  mini-pipeline. ... Days 13-14: Mock interviews...

You: What is my name?
Assistant: Your name is Alex — I remember what you tell me within this
  conversation.

You: What do you remember about me?
Assistant: Here's what I remember so far: your name is Alex; you have 6 years
  of experience; we've discussed Databricks, careers.
```

## Project structure

```
chatbot.py       ChatEngine, ConversationMemory, personas, demo responder
app.py           Streamlit chat UI (streaming, sidebar config, history export)
demo.py          CLI demo + interactive mode (stdlib only)
test_chatbot.py  unittest smoke tests for memory/streaming/personas
.env.example     environment-variable template for live mode
```

## Skills demonstrated

Conversational AI design · LangChain chat models · conversation memory and
fact extraction · persona/system-prompt engineering · streaming UI patterns
(Streamlit) · provider abstraction (OpenAI vs Azure OpenAI) · designing
honest offline demo modes for LLM apps
