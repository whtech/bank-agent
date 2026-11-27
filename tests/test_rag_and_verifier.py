from bank_agent.llm import parse_json
from bank_agent.rag.chunking import chunk_document
from bank_agent.verifier import verify

DOC = """# Sample Policy
Document ID: POL-X-1

## 1. Scope
Applies to cards.

## 2. Limits
### 2.1 Window
Disputes within 60 days.
### 2.2 Exception
Unauthorised: 120 days, except under section 2.1.
"""


def test_chunks_keep_section_numbers_and_paths():
    chunks = chunk_document(DOC, "fallback")
    assert [c.citation for c in chunks] == ["POL-X-1 §1", "POL-X-1 §2.1", "POL-X-1 §2.2"]
    assert chunks[2].heading_path == "2. Limits > 2.2 Exception"
    assert all("Document ID" not in c.text for c in chunks)


def test_long_sections_are_split_with_overlap():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_document(f"# T\n## 1. Big\n{body}", "t", max_chars=800, overlap=100)
    assert len(chunks) > 1 and all(c.section == "1" for c in chunks)


def test_retriever_finds_relevant_sections(retriever):
    cites = [h.chunk.citation for h in retriever.search("provisional credit above HKD 5,000 supervisor", k=4)]
    assert "POL-CARD-DSP-007 §5.2" in cites
    cites = [h.chunk.citation for h in retriever.search("late payment fee waiver", k=4)]
    assert any(c.startswith("GL-CARD-FEE-002") for c in cites)


EVIDENCE = {
    "F1": {"kind": "fact", "label": "txn T1002", "content": "Transaction T1002: posted 2026-11-16, HKD 1,580.00"},
    "F2": {"kind": "fact", "label": "eligibility", "content": "Eligibility for T1002: maximum credit HKD 1,580.00"},
    "P1": {"kind": "policy", "label": "§3.2", "content": "Duplicate charge within 3 calendar days."},
}
ELIG = {"T1002": {"max_credit": "1580.00", "provisional_credit_allowed": True}}
PROPOSALS = [{"action_type": "provisional_credit", "txn_id": "T1002", "amount": "1580.00"}]
GOOD = {
    "category": "duplicate_charge",
    "decision": "eligible",
    "staff_summary": "- T1002 duplicates an earlier posting [F1][P1]\n- Credit up to HKD 1,580.00 allowed [F2]",
    "customer_reply": "Thank you. We are reviewing the duplicate charge of HKD 1,580.00 and will update you.",
}


def test_good_draft_passes():
    assert verify(GOOD, EVIDENCE, ELIG, PROPOSALS) == []


def test_hallucinated_citation_and_amount_fail():
    bad = dict(GOOD, staff_summary="- Refund HKD 2,000.00 per policy [P7]")
    issues = " ".join(verify(bad, EVIDENCE, ELIG, PROPOSALS))
    assert "does not exist" in issues and "HKD 2,000" in issues


def test_uncited_bullet_and_reply_leak_fail():
    bad = dict(
        GOOD,
        staff_summary=GOOD["staff_summary"] + "\n- Customer seems honest",
        customer_reply="Your fraud flag is clear and you will be refunded [F1].",
    )
    issues = " ".join(verify(bad, EVIDENCE, ELIG, PROPOSALS))
    assert "without citation" in issues and "fraud flag" in issues and "will be refunded" in issues


def test_decision_must_match_rules():
    issues = verify(dict(GOOD, decision="not_eligible"), EVIDENCE, ELIG, PROPOSALS)
    assert any("not_eligible" in i for i in issues)


def test_parse_json_tolerates_fences_and_escapes():
    assert parse_json('Here:\n```json\n{"a": "say \\"hi\\" {x}", "b": 1}\n```') == {"a": 'say "hi" {x}', "b": 1}
    assert parse_json("no json") is None
