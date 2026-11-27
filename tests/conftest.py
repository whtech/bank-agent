from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from bank_agent.config import Settings
from bank_agent.core_banking.client import CoreBankingClient
from bank_agent.core_banking.legacy_app import CoreState
from bank_agent.memory import CaseMemory
from bank_agent.rag.embeddings import HashEmbedder
from bank_agent.rag.retriever import PolicyRetriever

TODAY = date(2026, 11, 27)


class ScriptedChatModel(BaseChatModel):
    """Returns pre-written replies in order, and records the prompts it received."""

    responses: list[AIMessage]
    received: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.received.append(list(messages))
        if not self.responses:
            raise AssertionError("ScriptedChatModel ran out of responses")
        return ChatResult(generations=[ChatGeneration(message=self.responses.pop(0))])


@pytest.fixture
def settings(tmp_path) -> Settings:
    return replace(
        Settings(),
        embedding_provider="hash",
        qdrant_url="",
        qdrant_path=":memory:",
        core_base_url="inproc",
        memory_db=":memory:",
        trace_dir=str(tmp_path / "runs"),
        today_override=TODAY.isoformat(),
    )


@pytest.fixture
def core_state(settings) -> CoreState:
    return CoreState.from_seed(settings.seed_file, TODAY)


@pytest.fixture
def core(settings, core_state) -> CoreBankingClient:
    return CoreBankingClient.from_settings(settings, core_state=core_state)


@pytest.fixture(scope="session")
def retriever() -> PolicyRetriever:
    s = replace(Settings(), embedding_provider="hash", qdrant_url="", qdrant_path=":memory:")
    return PolicyRetriever.from_settings(s, embedder=HashEmbedder())


@pytest.fixture
def memory() -> CaseMemory:
    return CaseMemory(":memory:")
