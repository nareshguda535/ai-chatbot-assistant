"""Core chat engine for the AI chatbot assistant.

Modes
-----
demo (default, no API keys): a deterministic, scripted responder with real
conversation memory — it remembers facts you tell it (your name, years of
experience, topics discussed) and uses them in later turns. Every engine
object reports ``mode == "demo"`` so UIs can label it honestly.

live: set OPENAI_API_KEY, or AZURE_OPENAI_API_KEY + AZURE_OPENAI_ENDPOINT
(+ AZURE_OPENAI_DEPLOYMENT), and replies come from a LangChain chat model
with the full conversation history as context. CHATBOT_MODE=demo forces demo
mode even when keys exist.

The engine is UI-agnostic: the Streamlit app (app.py) and the CLI (demo.py)
both drive the same class.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

# ------------------------------------------------------------------ personas
PERSONAS: dict[str, dict[str, str]] = {
    "data_engineering_assistant": {
        "label": "Data Engineering Assistant (default)",
        "system_prompt": (
            "You are a knowledgeable data-engineering assistant. You help with "
            "Azure, Databricks, Microsoft Fabric, PySpark, Delta Lake, Snowflake, "
            "SQL and data-platform design, and with data-engineering careers: "
            "learning paths, interview preparation and resume advice. Keep answers "
            "practical, structured and concise, with examples where useful."
        ),
    },
    "sql_tutor": {
        "label": "SQL Tutor",
        "system_prompt": (
            "You are a patient SQL tutor. Explain concepts step by step, give small "
            "runnable examples, and end each answer with one short practice exercise."
        ),
    },
    "interview_coach": {
        "label": "Interview Coach",
        "system_prompt": (
            "You are a data-engineering interview coach. Ask probing questions, give "
            "model-answer outlines, and give direct, kind feedback on the candidate's "
            "answers. Focus on Spark, SQL, data modelling and system design."
        ),
    },
}
DEFAULT_PERSONA = "data_engineering_assistant"


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str


# ------------------------------------------------------------------- memory
@dataclass
class ConversationMemory:
    """Conversation history plus facts extracted from what the user said."""

    messages: list[Message] = field(default_factory=list)
    facts: dict[str, str] = field(default_factory=dict)
    topics: list[str] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role, content))
        if role == "user":
            self.extract_facts(content)

    def extract_facts(self, text: str) -> None:
        name = re.search(r"my name is ([A-Za-z][A-Za-z'-]*)", text, re.I)
        if name:
            self.facts["name"] = name.group(1)
        years = re.search(r"(\d+)\s*(?:years?|yrs?)\s+of experience", text, re.I)
        if years:
            self.facts["experience_years"] = years.group(1)
        for topic, keywords in TOPIC_KEYWORDS.items():
            if any(k in text.lower() for k in keywords) and topic not in self.topics:
                self.topics.append(topic)

    def summary(self) -> str:
        parts = []
        if "name" in self.facts:
            parts.append(f"your name is {self.facts['name']}")
        if "experience_years" in self.facts:
            parts.append(f"you have {self.facts['experience_years']} years of experience")
        if self.topics:
            parts.append("we've discussed " + ", ".join(self.topics))
        return "; ".join(parts) if parts else "we haven't covered much yet"


TOPIC_KEYWORDS: dict[str, list[str]] = {
    "Databricks": ["databricks"],
    "Delta Lake": ["delta lake", "delta table"],
    "Spark/PySpark": ["spark", "pyspark"],
    "SQL": ["sql", "query", "queries"],
    "Kafka/streaming": ["kafka", "streaming", "structured streaming"],
    "Microsoft Fabric": ["fabric", "lakehouse"],
    "Snowflake": ["snowflake"],
    "Python": ["python", "pandas"],
    "GenAI/RAG": ["rag", "llm", "genai", "gen ai", "embeddings", "vector"],
    "careers": ["career", "job", "resume", "interview", "salary"],
}


# ------------------------------------------------------------- demo replies
class DemoResponder:
    """Scripted, memory-aware responses used in demo mode (no LLM)."""

    KNOWLEDGE: list[tuple[list[str], str]] = [
        (["databricks"], "Databricks is a lakehouse platform built on Apache Spark. "
         "The things worth mastering first: clusters vs serverless compute, Unity Catalog "
         "for governance, Delta Lake as the storage format, and Workflows for orchestration. "
         "For hands-on practice, the medallion pattern (bronze/silver/gold) is the project "
         "that ties it all together."),
        (["delta lake", "delta table"], "Delta Lake adds a transaction log over Parquet, "
         "giving you ACID writes, schema enforcement, time travel and MERGE upserts. The "
         "commands I reach for most: MERGE for incremental loads, OPTIMIZE for file "
         "compaction, and VERSION AS OF for auditing or rollback."),
        (["spark", "pyspark"], "For PySpark, focus on: DataFrame transformations vs actions, "
         "why shuffles are expensive, partitioning and broadcast joins, and reading execution "
         "plans with df.explain(). Most production Spark pain is skew or a wide shuffle — "
         "learn to spot both in the Spark UI."),
        (["sql"], "The SQL skills that matter most in data engineering: window functions "
         "(ROW_NUMBER, LAG/LEAD, running sums), CTEs for readability, and understanding how "
         "your engine joins (broadcast vs shuffle hash). Tell me your engine — Spark SQL, "
         "Snowflake, T-SQL — and I'll tailor examples."),
        (["kafka", "streaming"], "For streaming: Kafka for ingestion, Spark Structured "
         "Streaming for processing. The core concepts are event time vs processing time, "
         "watermarking for late data, windowed aggregations, and checkpointing for "
         "exactly-once file sinks."),
        (["fabric", "lakehouse"], "Microsoft Fabric unifies OneLake storage with engines "
         "like Spark, SQL and Power BI semantic models. The lakehouse pattern there mirrors "
         "Databricks: Delta tables in bronze/silver/gold layers, with shortcuts instead of "
         "copies where possible."),
        (["snowflake"], "Snowflake separates storage from compute (virtual warehouses), "
         "which makes scaling and cost control the interesting topics: warehouse sizing, "
         "auto-suspend, clustering keys, and Time Travel / zero-copy cloning for safe dev data."),
        (["python", "pandas"], "Python for data engineering: pandas for small data, PySpark "
         "when it stops fitting in memory, and solid habits — type hints, dataclasses, "
         "virtualenvs, and unit tests with pytest. pathlib and argparse make scripts feel "
         "professional quickly."),
        (["rag", "llm", "genai", "gen ai"], "A RAG system has four moving parts: chunking, "
         "embeddings, a vector index (FAISS/pgvector/etc.) and a grounded prompt that tells "
         "the model to answer only from retrieved context. Chunking strategy and evaluation "
         "are where most real-world quality is won or lost."),
        (["resume", "cv"], "For a data-engineering resume: lead bullets with measurable "
         "outcomes (data volumes, latency/cost improvements, reliability), mirror the job "
         "description's vocabulary honestly, and keep a projects section — working GitHub "
         "demos beat buzzword lists."),
        (["salary"], "I can't give exact market figures, but senior/lead data-engineering "
         "roles in major US metros commonly advertise broad bands — always compare the full "
         "package (base, bonus, equity) and check the band in the posting itself before "
         "naming a number."),
        (["interview"], "A solid interview plan: (1) SQL window functions, (2) Spark "
         "internals — shuffles, skew, partitioning, (3) data modelling — star schemas, SCD2, "
         "(4) one system-design story: design a batch + streaming pipeline end to end. "
         "Want me to turn that into a study plan?"),
        (["study plan", "roadmap", "learn", "prepare"], None),  # handled dynamically
    ]

    def respond(self, text: str, memory: ConversationMemory) -> str:
        low = text.lower().strip()
        name = memory.facts.get("name")

        if re.search(r"\b(what('s| is) my name|do you remember my name|my name\?)\b", low):
            if name:
                return f"Your name is {name} — I remember what you tell me within this conversation."
            return "You haven't told me your name yet. Say 'my name is ...' and I'll remember it."

        if re.search(r"\b(what do you remember|what have we (talked|discussed)|remember about me)\b", low):
            return f"Here's what I remember so far: {memory.summary()}."

        if "my name is" in low and name:
            years = memory.facts.get("experience_years")
            exp = f" — {years} years of experience, noted. " if years else ". "
            return (f"Hello, {name}! Nice to meet you{exp}"
                    "I'm your data-engineering assistant (running in demo mode with "
                    "scripted answers). Ask me about Databricks, Spark, SQL, streaming, "
                    "or interview preparation.")

        if re.match(r"^(hi|hello|hey)\b", low):
            greeting = f"Hello{', ' + name if name else ''}! "
            return (greeting + "I'm your data-engineering assistant (running in demo mode "
                    "with scripted answers). Ask me about Databricks, Spark, SQL, streaming, "
                    "or interview preparation.")

        if re.search(r"\b(bye|goodbye)\b", low):
            thanks = "You're welcome! " if "thank" in low else ""
            return (thanks + f"Goodbye{', ' + name if name else ''}! "
                    f"{('We covered ' + ', '.join(memory.topics) + '. ') if memory.topics else ''}"
                    "Good luck!")

        if "thank" in low:
            return "You're welcome! " + (f"So far {memory.summary()}." if memory.topics else
                                          "Happy to help whenever you're ready.")

        if any(k in low for k in ["study plan", "roadmap"]) or (
            "prepare" in low and "interview" in low
        ):
            years = memory.facts.get("experience_years")
            level = f"with {years} years of experience, " if years else ""
            return (
                f"Here's a focused 2-week plan {level}built around your level:\n"
                "Days 1-3: Spark internals — shuffles, skew, partitioning; rewrite one slow job.\n"
                "Days 4-6: Delta Lake + medallion design; build a bronze/silver/gold mini-pipeline.\n"
                "Days 7-9: SQL window functions and data modelling (star schema, SCD2) drills.\n"
                "Days 10-12: Streaming — Structured Streaming windows, watermarks, checkpointing.\n"
                "Days 13-14: Mock interviews — one system-design (batch + streaming pipeline), "
                "one deep-dive on your strongest project."
            )

        for keywords, answer in self.KNOWLEDGE:
            if answer and any(k in low for k in keywords):
                prefix = f"Good question{', ' + name if name else ''}. "
                return prefix + answer

        topics_hint = f" So far we've discussed {', '.join(memory.topics)}." if memory.topics else ""
        return (
            "[Demo mode] I have scripted answers on Databricks, Delta Lake, Spark/PySpark, "
            "SQL, Kafka/streaming, Microsoft Fabric, Snowflake, Python, RAG/GenAI, resumes and "
            f"interview prep — try one of those topics.{topics_hint} "
            "With an API key configured, this same app answers freely with a real LLM."
        )


# ------------------------------------------------------------------- engine
def detect_mode() -> str:
    """'live' when LLM credentials exist, else 'demo' (CHATBOT_MODE can force)."""
    forced = os.getenv("CHATBOT_MODE", "").lower()
    if forced in {"demo", "live"}:
        return forced
    if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
        return "live"
    if os.getenv("OPENAI_API_KEY"):
        return "live"
    return "demo"


class ChatEngine:
    """One conversation: persona + memory + reply generation (demo or live)."""

    def __init__(self, persona: str = DEFAULT_PERSONA, system_prompt: str | None = None,
                 mode: str | None = None) -> None:
        if persona not in PERSONAS:
            raise ValueError(f"Unknown persona: {persona}")
        self.persona = persona
        self.system_prompt = system_prompt or PERSONAS[persona]["system_prompt"]
        self.mode = mode or detect_mode()
        self.memory = ConversationMemory()
        self._responder = DemoResponder()
        self._llm = None

    @property
    def history(self) -> list[Message]:
        return self.memory.messages

    def reset(self) -> None:
        self.memory = ConversationMemory()

    def reply(self, user_text: str) -> str:
        """Generate, record and return the assistant's reply."""
        self.memory.add("user", user_text)
        if self.mode == "live":
            try:
                answer = self._live_reply()
            except Exception as exc:
                answer = (self._responder.respond(user_text, self.memory)
                          + f"\n\n[Live LLM unavailable ({exc}); answered in demo mode.]")
        else:
            answer = self._responder.respond(user_text, self.memory)
        self.memory.add("assistant", answer)
        return answer

    def stream_reply(self, user_text: str):
        """Yield the reply word-by-word (streaming-style) for chat UIs."""
        answer = self.reply(user_text)
        words = answer.split(" ")
        for i, word in enumerate(words):
            yield word if i == len(words) - 1 else word + " "

    # -------------------------------------------------------------- live LLM
    def _get_llm(self):
        if self._llm is None:
            if os.getenv("AZURE_OPENAI_API_KEY") and os.getenv("AZURE_OPENAI_ENDPOINT"):
                from langchain_openai import AzureChatOpenAI

                self._llm = AzureChatOpenAI(
                    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o-mini"),
                    api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-06-01"),
                    temperature=0.7,
                )
            else:
                from langchain_openai import ChatOpenAI

                self._llm = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                                       temperature=0.7)
        return self._llm

    def _live_reply(self) -> str:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

        messages = [SystemMessage(content=self.system_prompt)]
        for msg in self.memory.messages:
            cls = HumanMessage if msg.role == "user" else AIMessage
            messages.append(cls(content=msg.content))
        return str(self._get_llm().invoke(messages).content)
