"""HTTP API: start a case, then approve or reject its proposed actions.

uvicorn bank_agent.api:app --reload
POST /cases                      {"customer_id": "C001", "staff_id": "S1001", "request": "...", "attachment": null}
GET  /cases/{thread_id}
POST /cases/{thread_id}/approval {"approved": true, "approver_id": "S2001", "role": "officer"}
"""

from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from bank_agent.service import AgentService, CaseResult

app = FastAPI(title="Card-dispute agent", version="0.1.0")


@lru_cache(maxsize=1)
def service() -> AgentService:
    return AgentService()


class CaseRequest(BaseModel):
    customer_id: str = Field(examples=["C001"])
    staff_id: str = Field(examples=["S1001"])
    request: str = Field(examples=["Customer says he was charged twice at Citysuper last week."])
    attachment: str | None = None


class Approval(BaseModel):
    approved: bool
    approver_id: str
    role: str = "officer"
    comment: str = ""


def _view(r: CaseResult) -> dict:
    st = r.state
    return {
        "thread_id": r.thread_id,
        "status": r.status,
        "injection_flags": st.get("injection_flags", []),
        "plan": st.get("plan"),
        "tool_calls": [
            {"tool": m.name, "result": str(m.content)[:500]} for m in st.get("messages", []) if m.type == "tool"
        ],
        "evidence": st.get("evidence", {}),
        "eligibility": st.get("eligibility", {}),
        "draft": st.get("draft"),
        "verification_issues": st.get("issues", []),
        "self_corrections": st.get("corrections", 0),
        "pending_approval": r.pending_approval,
        "approvals": st.get("approvals", []),
        "executions": st.get("executions", []),
    }


@app.get("/health")
def health() -> dict:
    return {"ok": True}


@app.post("/cases")
def start_case(body: CaseRequest) -> dict:
    return _view(service().start(**body.model_dump()))


@app.get("/cases/{thread_id}")
def get_case(thread_id: str) -> dict:
    svc = service()
    snapshot = svc.graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.values:
        raise HTTPException(404, "case not found")
    return _view(svc._result(thread_id, {}))


@app.post("/cases/{thread_id}/approval")
def approve_case(thread_id: str, body: Approval) -> dict:
    svc = service()
    snapshot = svc.graph.get_state({"configurable": {"thread_id": thread_id}})
    if not snapshot.interrupts:
        raise HTTPException(409, "case is not awaiting approval")
    return _view(svc.resume(thread_id, **body.model_dump()))
