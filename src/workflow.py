from __future__ import annotations

import re
from typing import TypedDict

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from src.llm import generate_grounded_answer
from src.routing import classify_route, make_retrieval_query
from src.tools import choose_tool_note, draft_support_ticket


class SupportState(TypedDict, total=False):
    question: str
    route: str
    route_reason: str
    needs_human: bool
    attempts: int
    retrieval_query: str
    documents: list[Document]
    evidence_score: float
    tool_name: str
    tool_note: str
    answer: str
    sources: list[dict[str, str]]
    status: str
    trace: list[str]


def _append_trace(state: SupportState, message: str) -> list[str]:
    return [*state.get("trace", []), message]


def _lexical_evidence_score(question: str, docs: list[Document]) -> float:
    """Explainable quality estimate used only to choose retry/escalation, not as a truth score."""
    terms = {word for word in re.findall(r"[a-zA-Z]{4,}", question.lower())}
    terms -= {"what", "when", "where", "with", "that", "this", "from", "your", "have", "will"}
    if not terms or not docs:
        return 0.0
    doc_text = " ".join(doc.page_content.lower() for doc in docs)
    overlap = sum(term in doc_text for term in terms)
    return round(overlap / len(terms), 2)


def _sources_from_docs(documents: list[Document]) -> list[dict[str, str]]:
    seen: set[tuple[str, str]] = set()
    sources: list[dict[str, str]] = []
    for doc in documents:
        filename = str(doc.metadata.get("source", "unknown source"))
        page = doc.metadata.get("page")
        location = f"page {page + 1}" if isinstance(page, int) else "text"
        key = (filename, location)
        if key not in seen:
            seen.add(key)
            sources.append({"source": filename, "location": location, "preview": doc.page_content[:280]})
    return sources


def build_support_workflow(vectorstore, llm=None):
    """Build a small LangGraph workflow with visible routing, retrieval, retry, tool use, and escalation."""

    def guard_input(state: SupportState) -> SupportState:
        decision = classify_route(state["question"])
        return {
            "route": decision.route,
            "route_reason": decision.reason,
            "needs_human": decision.needs_human,
            "attempts": state.get("attempts", 0),
            "trace": _append_trace(state, f"Guard: {decision.reason}"),
        }

    def route_request(state: SupportState) -> SupportState:
        return {
            "trace": _append_trace(state, f"Route selected: {state['route']}"),
        }

    def select_tool(state: SupportState) -> SupportState:
        tool_name, tool_note = choose_tool_note(state["question"], state["route"])
        return {
            "tool_name": tool_name,
            "tool_note": tool_note,
            "trace": _append_trace(state, f"Tool selected: {tool_name}"),
        }

    def retrieve(state: SupportState) -> SupportState:
        attempt = state.get("attempts", 0)
        query = make_retrieval_query(state["question"], state["route"], attempt)
        docs = vectorstore.similarity_search(query, k=4)
        score = _lexical_evidence_score(state["question"], docs)
        return {
            "retrieval_query": query,
            "documents": docs,
            "evidence_score": score,
            "trace": _append_trace(
                state,
                f"Retrieved {len(docs)} chunk(s) on attempt {attempt + 1}; heuristic evidence score={score}.",
            ),
        }

    def rewrite_query(state: SupportState) -> SupportState:
        next_attempt = state.get("attempts", 0) + 1
        return {
            "attempts": next_attempt,
            "trace": _append_trace(state, "Evidence looked weak; rewrote the retrieval query with route-specific terms."),
        }

    def generate_answer(state: SupportState) -> SupportState:
        docs = state.get("documents", [])
        answer = generate_grounded_answer(
            llm=llm,
            question=state["question"],
            documents=docs,
            tool_note=state.get("tool_note", ""),
        )
        return {
            "answer": answer,
            "sources": _sources_from_docs(docs),
            "status": "answered",
            "trace": _append_trace(state, "Generated a grounded answer with the LCEL prompt → model → parser chain."),
        }

    def human_escalation(state: SupportState) -> SupportState:
        route = state.get("route", "general")
        ticket = draft_support_ticket.invoke({"category": route, "summary": state["question"]})
        answer = (
            "## Human review required\n\n"
            "This request is intentionally not automated because it could change an account, payment, or order, "
            "or because the available evidence was too weak.\n\n"
            f"**Escalation draft:** {ticket}"
        )
        return {
            "answer": answer,
            "sources": _sources_from_docs(state.get("documents", [])),
            "status": "escalated",
            "tool_name": "draft_support_ticket",
            "tool_note": ticket,
            "trace": _append_trace(state, "Stopped automation and created a non-submitting human-review ticket draft."),
        }

    def after_guard(state: SupportState) -> str:
        return "human_escalation" if state.get("needs_human") else "route_request"

    def after_grade(state: SupportState) -> str:
        if state.get("documents") and state.get("evidence_score", 0.0) >= 0.15:
            return "generate_answer"
        if state.get("attempts", 0) < 1:
            return "rewrite_query"
        return "human_escalation"

    graph = StateGraph(SupportState)
    graph.add_node("guard_input", guard_input)
    graph.add_node("route_request", route_request)
    graph.add_node("select_tool", select_tool)
    graph.add_node("retrieve", retrieve)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("human_escalation", human_escalation)

    graph.add_edge(START, "guard_input")
    graph.add_conditional_edges(
        "guard_input",
        after_guard,
        {"route_request": "route_request", "human_escalation": "human_escalation"},
    )
    graph.add_edge("route_request", "select_tool")
    graph.add_edge("select_tool", "retrieve")
    graph.add_conditional_edges(
        "retrieve",
        after_grade,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query",
            "human_escalation": "human_escalation",
        },
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("generate_answer", END)
    graph.add_edge("human_escalation", END)

    return graph.compile()
