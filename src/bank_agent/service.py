"""Wires the dependencies together and exposes start/resume for the CLI, API and evaluation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.types import Command

from bank_agent.config import Settings, get_settings
from bank_agent.core_banking.client import CoreBankingClient
from bank_agent.graph import Deps, build_graph
from bank_agent.llm import make_llm
from bank_agent.memory import CaseMemory
from bank_agent.rag.retriever import PolicyRetriever
from bank_agent.tracing import Tracer


@dataclass
class CaseResult:
    thread_id: str
    status: str
    state: dict
    pending_approval: dict | None


class AgentService:
    def __init__(
        self,
        settings: Settings | None = None,
        llm: BaseChatModel | None = None,
        core: CoreBankingClient | None = None,
        retriever: PolicyRetriever | None = None,
        memory: CaseMemory | None = None,
    ):
        self.settings = settings or get_settings()
        self.deps = Deps(
            settings=self.settings,
            llm=llm or make_llm(self.settings),
            core=core or CoreBankingClient.from_settings(self.settings),
            retriever=retriever or PolicyRetriever.from_settings(self.settings),
            memory=memory or CaseMemory(self.settings.memory_db),
            tracer=Tracer(self.settings.trace_dir),
        )
        self.graph = build_graph(self.deps)

    def _result(self, thread_id: str, out: dict[str, Any]) -> CaseResult:
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        pending = None
        if snapshot.interrupts:
            pending = snapshot.interrupts[0].value
        state = dict(snapshot.values)
        return CaseResult(thread_id, "awaiting_approval" if pending else state.get("status", "unknown"), state, pending)

    def start(
        self,
        *,
        customer_id: str,
        request: str,
        staff_id: str,
        attachment: str | None = None,
        thread_id: str | None = None,
    ) -> CaseResult:
        thread_id = thread_id or f"case-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
        out = self.graph.invoke(
            {
                "thread_id": thread_id,
                "customer_id": customer_id.upper(),
                "staff_id": staff_id,
                "request": request,
                "attachment": attachment,
            },
            config,
        )
        return self._result(thread_id, out)

    def resume(
        self,
        thread_id: str,
        *,
        approved: bool,
        approver_id: str,
        role: str,
        comment: str = "",
        decisions: dict | None = None,
    ) -> CaseResult:
        config = {"configurable": {"thread_id": thread_id}, "recursion_limit": 60}
        payload = {
            "approved": approved,
            "approver_id": approver_id,
            "role": role,
            "comment": comment,
            "decisions": decisions or {},
        }
        out = self.graph.invoke(Command(resume=payload), config)
        return self._result(thread_id, out)
